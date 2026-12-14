import math
from os import getenv

import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from evalarena.evaluation.llm_evaluator import (
    LLMResponseEvaluator,
)


class SemanticEvaluator:
    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        device="cpu",
    ):

        # Validate the model name.
        if not isinstance(model_name, str):
            raise ValueError("Invalid model name.")

        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        self.model_name = model_name
        self.device = device
        self.model = None

        # Reuse our previous lexical evaluator.
        self.lexical_evaluator = LLMResponseEvaluator()

    def load(self):
        if self.is_loaded():
            return self
        revision = (
            getenv("EMBEDDING_REVISION")
            if self.model_name == "sentence-transformers/all-MiniLM-L6-v2"
            else None
        )

        # Load the pretrained embedding model.
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            revision=revision or None,
        )

        self.model.eval()

        return self

    def is_loaded(self):

        # Check whether the model is ready.
        return self.model is not None

    def _check_loaded(self):

        if not self.is_loaded():
            raise RuntimeError("Load the embedding model first.")

    def _validate_text(self, text):

        # Check that text is valid.
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        if not text.strip():
            raise ValueError("Text cannot be empty.")

    def encode(self, texts):

        self._check_loaded()

        # Support a single sentence.
        if isinstance(texts, str):
            texts = [texts]

        # Validate the input collection.
        if not isinstance(texts, (list, tuple)):
            raise ValueError("Invalid text collection.")

        if not texts:
            raise ValueError("Texts cannot be empty.")

        for text in texts:
            self._validate_text(text)

        assert self.model is not None
        # Convert sentences into normalized embeddings.
        with torch.inference_mode():
            embeddings = self.model.encode(
                list(texts),
                convert_to_tensor=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

        return embeddings

    def cosine_similarity(self, first, second):

        # Check embedding types.
        if not isinstance(first, torch.Tensor):
            raise ValueError("First embedding must be a tensor.")

        if not isinstance(second, torch.Tensor):
            raise ValueError("Second embedding must be a tensor.")

        # Check embedding dimensions.
        if first.ndim != 1 or second.ndim != 1:
            raise ValueError("Embeddings must be one-dimensional.")

        if first.shape != second.shape:
            raise ValueError("Embedding shapes must match.")

        if first.numel() == 0:
            raise ValueError("Embeddings cannot be empty.")

        # Reject invalid numerical values.
        if not torch.isfinite(first).all():
            raise ValueError("Invalid first embedding.")

        if not torch.isfinite(second).all():
            raise ValueError("Invalid second embedding.")

        first = first.float()
        second = second.to(
            device=first.device,
            dtype=torch.float32,
        )

        # Cosine similarity requires nonzero vectors.
        if first.norm().item() == 0:
            raise ValueError("First embedding is zero.")

        if second.norm().item() == 0:
            raise ValueError("Second embedding is zero.")

        # Calculate cosine similarity.
        similarity = F.cosine_similarity(
            first,
            second,
            dim=0,
        )

        return float(similarity.clamp(-1.0, 1.0).item())

    def similarity(self, prediction, reference):

        self._check_loaded()

        self._validate_text(reference)

        if not isinstance(prediction, str):
            raise ValueError("Prediction must be a string.")

        # Empty answers receive zero similarity.
        if not prediction.strip():
            return 0.0

        # Encode both sentences together.
        embeddings = self.encode([prediction, reference])

        return self.cosine_similarity(
            embeddings[0],
            embeddings[1],
        )

    def evaluate(
        self,
        prediction,
        reference,
        keywords=None,
        semantic_weight=0.7,
    ):

        self._check_loaded()

        # Validate the evaluation weight.
        if not math.isfinite(semantic_weight):
            raise ValueError("Invalid semantic weight.")

        if not 0 <= semantic_weight <= 1:
            raise ValueError("Semantic weight must be between 0 and 1.")

        # Calculate lexical evaluation scores.
        lexical = self.lexical_evaluator.evaluate(
            prediction=prediction,
            reference=reference,
            keywords=keywords,
        )

        # Calculate semantic similarity.
        cosine = self.similarity(
            prediction,
            reference,
        )

        # Convert negative similarity to zero.
        semantic_score = max(0.0, cosine)

        lexical_score = lexical["overall_score"]

        lexical_weight = 1.0 - semantic_weight

        # Combine semantic and lexical scores.
        combined_score = semantic_score * semantic_weight + lexical_score * lexical_weight

        # Assign a similarity rating.
        if combined_score >= 0.8:
            rating = "High Similarity"

        elif combined_score >= 0.5:
            rating = "Moderate Similarity"

        else:
            rating = "Low Similarity"

        return {
            "prediction": prediction,
            "reference": reference,
            "cosine_similarity": cosine,
            "semantic_score": semantic_score,
            "lexical_score": lexical_score,
            "combined_score": combined_score,
            "semantic_weight": semantic_weight,
            "lexical_weight": lexical_weight,
            "rating": rating,
            "lexical_details": lexical,
        }

    def evaluate_batch(
        self,
        examples,
        semantic_weight=0.7,
    ):

        self._check_loaded()

        # Validate the evaluation examples.
        if not isinstance(examples, (list, tuple)):
            raise ValueError("Invalid examples.")

        if not examples:
            raise ValueError("Examples cannot be empty.")

        results = []

        # Evaluate every answer.
        for example in examples:
            if not isinstance(example, dict):
                raise ValueError("Invalid example.")

            if "prediction" not in example:
                raise ValueError("Missing prediction.")

            if "reference" not in example:
                raise ValueError("Missing reference.")

            result = self.evaluate(
                prediction=example["prediction"],
                reference=example["reference"],
                keywords=example.get("keywords"),
                semantic_weight=semantic_weight,
            )

            results.append(result)

        # Calculate average scores.
        metrics = [
            "cosine_similarity",
            "semantic_score",
            "lexical_score",
            "combined_score",
        ]

        averages = {
            metric: sum(result[metric] for result in results) / len(results) for metric in metrics
        }

        # Count similarity ratings.
        ratings: dict[str, int] = {}

        for result in results:
            rating = result["rating"]

            ratings[rating] = ratings.get(rating, 0) + 1

        return {
            "model": self.model_name,
            "total_examples": len(results),
            "averages": averages,
            "ratings": ratings,
            "results": results,
        }

    def get_model_info(self):

        self._check_loaded()

        assert self.model is not None
        # Count model parameters.
        parameters = sum(parameter.numel() for parameter in self.model.parameters())

        return {
            "model_name": self.model_name,
            "embedding_dimension": (self.model.get_sentence_embedding_dimension()),
            "parameters": parameters,
            "device": str(self.device),
        }
