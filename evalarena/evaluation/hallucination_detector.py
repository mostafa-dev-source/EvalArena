import math
import re
from os import getenv

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from evalarena.evaluation.grounding import (
    bounded,
    competing_values,
    count,
    injected,
    unsafe_support,
    weak_conflict,
    words,
)


class HallucinationDetector:
    def __init__(
        self,
        model_name="cross-encoder/nli-MiniLM2-L6-H768",
        device="cpu",
        confidence_threshold=0.8,
    ):

        # Validate the model name.
        if not isinstance(model_name, str):
            raise ValueError("Invalid model name.")

        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        # Validate the confidence threshold.
        if not math.isfinite(confidence_threshold):
            raise ValueError("Invalid confidence threshold.")

        if not 0.5 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.5 and 1.")

        self.model_name = model_name
        self.device = torch.device(device)

        self.confidence_threshold = confidence_threshold

        self.tokenizer = None
        self.model = None
        self.label_mapping = {}

    def load(self):
        if self.is_loaded():
            return self

        # Load the tokenizer and classification model.
        revision = (
            getenv("NLI_REVISION") if self.model_name == "cross-encoder/nli-MiniLM2-L6-H768" else None
        )
        kwargs = {"revision": revision} if revision else {}
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)

        model = AutoModelForSequenceClassification.from_pretrained(self.model_name, **kwargs)

        model = model.to(self.device)
        model.eval()

        # Read the labels from the model configuration.
        label_mapping = {
            int(index): str(label).lower().strip() for index, label in model.config.id2label.items()
        }

        required_labels = {
            "entailment",
            "contradiction",
            "neutral",
        }

        # Reject incompatible classification models.
        if len(label_mapping) != 3 or set(label_mapping.values()) != required_labels:
            raise ValueError("Model must provide valid NLI labels.")

        self.tokenizer = tokenizer
        self.model = model
        self.label_mapping = label_mapping

        return self

    def is_loaded(self):

        # Check whether the model is ready.
        return self.model is not None and self.tokenizer is not None

    def _check_loaded(self):

        if not self.is_loaded():
            raise RuntimeError("Load the NLI model first.")

    def _validate_text(self, text):

        # Reject invalid or empty text.
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        if not text.strip():
            raise ValueError("Text cannot be empty.")

    def predict_relationship(
        self,
        evidence,
        claim,
    ):

        self._check_loaded()

        self._validate_text(evidence)
        self._validate_text(claim)

        bounded(claim, 1000)
        bounded(evidence, 16000, empty=True)
        return self._predict([evidence], claim)[0]

    def _predict(self, passages, claim):
        if self.tokenizer is None or self.model is None:
            raise RuntimeError("Load the NLI model first.")
        inputs = (
            self.tokenizer(passages[0], claim, return_tensors="pt", truncation=False)
            if len(passages) == 1
            else self.tokenizer(
                passages, [claim] * len(passages), padding=True, return_tensors="pt", truncation=False
            )
        )

        # Check the model context length.
        max_length = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if max_length is not None:
            if inputs["input_ids"].shape[1] > max_length:
                raise ValueError("Evidence and claim exceed context length.")

        # Move input tensors to the selected device.
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        # Run the classification model.
        self.model.eval()

        with torch.inference_mode():
            count("nli_calls")
            output = self.model(**inputs)
            if tuple(output.logits.shape) != (len(passages), 3):
                raise RuntimeError("Unexpected NLI output size.")
            batch = torch.softmax(output.logits.float(), dim=-1)
        return [self._scores(row) for row in batch]

    def _scores(self, probabilities):

        # Check that the model returned valid scores.
        if probabilities.numel() != 3:
            raise RuntimeError("Unexpected NLI output size.")

        if not torch.isfinite(probabilities).all():
            raise RuntimeError("Invalid NLI probabilities.")

        # Associate probabilities with their labels.
        scores = {
            self.label_mapping[index]: float(probability.item())
            for index, probability in enumerate(probabilities)
        }

        # Find the most probable relationship.
        relationship = max(
            scores,
            key=scores.__getitem__,
        )

        return {
            "relationship": relationship,
            "confidence": scores[relationship],
            "probabilities": scores,
        }

    def verify_claim(
        self,
        claim,
        evidence,
    ):

        self._check_loaded()
        self._validate_text(claim)

        bounded(claim, 1000)
        bounded(evidence, 16000, empty=True)
        # Missing evidence means the claim is unverified.
        if not isinstance(evidence, str):
            raise ValueError("Evidence must be a string.")

        if not evidence.strip():
            return {
                "claim": claim,
                "evidence": evidence,
                "status": "Unverified",
                "relationship": None,
                "confidence": None,
                "probabilities": None,
                "reason": "No evidence provided.",
            }

        if injected(claim) or injected(evidence):
            raise ValueError("Untrusted instructions quarantined")
        passages = list(
            dict.fromkeys(p.strip() for p in re.split(r"(?<=[.!?])\s+|[\r\n]+", evidence) if p.strip())
        )
        if len(passages) > 32:
            raise ValueError("Evidence passage budget exceeded")
        predictions = []
        for start in range(0, len(passages), 4):
            predictions.extend(self._predict(passages[start : start + 4], claim))
        return self.decide(claim, passages, predictions, self.confidence_threshold)

    @classmethod
    def decide(cls, claim, passages, predictions, threshold):
        results = [
            cls._decision(claim, p, score, threshold)
            for p, score in zip(passages, predictions, strict=True)
        ]
        decisive = [r for r in results if r["status"] != "Unverified"]
        best = max(decisive or results, key=lambda r: r["confidence"])
        conflict = len({r["status"] for r in decisive}) > 1 or competing_values(claim, passages)
        result = {**best, "conflict": conflict, "passages": results}
        if conflict:
            result.update(status="Unverified", reason="Conflicting evidence passages.")
        return result

    @staticmethod
    def _decision(claim, evidence, prediction, threshold):

        relationship = prediction["relationship"]
        confidence = prediction["confidence"]

        # Avoid strong decisions with low confidence.
        if confidence < threshold:
            status = "Unverified"
            reason = "Insufficient model confidence."

        elif len(words(evidence)) >= 2 and not words(evidence) & words(claim):
            status = "Unverified"
            reason = "No shared content terms."

        elif (
            relationship == "entailment"
            and len(words(evidence)) >= 2
            and unsafe_support(claim, evidence)
        ):
            status = "Unverified"
            reason = "Claim qualifiers or values are not established."

        elif relationship == "entailment":
            status = "Supported"
            reason = "Evidence supports the claim."

        elif relationship == "contradiction" and weak_conflict(claim, evidence):
            status = "Unverified"
            reason = "Insufficient evidence of direct conflict."

        elif relationship == "contradiction":
            status = "Contradicted"
            reason = "Evidence contradicts the claim."

        else:
            status = "Unverified"
            reason = "Evidence does not establish the claim."

        return {
            "claim": claim,
            "evidence": evidence,
            "status": status,
            "relationship": relationship,
            "confidence": confidence,
            "probabilities": prediction["probabilities"],
            "reason": reason,
        }

    def evaluate_response(
        self,
        claims,
        evidence,
    ):

        self._check_loaded()

        # Validate the collection of claims.
        if not isinstance(claims, (list, tuple)):
            raise ValueError("Claims must be a list or tuple.")

        if not claims:
            raise ValueError("Claims cannot be empty.")

        for claim in claims:
            self._validate_text(claim)

        if not isinstance(evidence, str):
            raise ValueError("Evidence must be a string.")

        # Verify each claim independently.
        results = [
            self.verify_claim(
                claim=claim,
                evidence=evidence,
            )
            for claim in claims
        ]

        # Count the verification results.
        supported = sum(result["status"] == "Supported" for result in results)

        contradicted = sum(result["status"] == "Contradicted" for result in results)

        unverified = sum(result["status"] == "Unverified" for result in results)

        total = len(results)

        # Calculate evidence-based evaluation metrics.
        supported_rate = supported / total

        contradiction_rate = contradicted / total

        unverified_rate = unverified / total

        # Measure claims not established by the evidence.
        risk_score = (contradicted + unverified) / total

        # Assign an overall evidence status.
        if contradicted > 0:
            status = "Contains Contradictions"

        elif unverified > 0:
            status = "Partially Unverified"

        else:
            status = "Fully Supported"

        return {
            "total_claims": total,
            "supported_claims": supported,
            "contradicted_claims": contradicted,
            "unverified_claims": unverified,
            "supported_rate": supported_rate,
            "contradiction_rate": contradiction_rate,
            "unverified_rate": unverified_rate,
            "risk_score": risk_score,
            "status": status,
            "results": results,
        }

    def evaluate_batch(self, examples):

        self._check_loaded()

        # Validate the evaluation dataset.
        if not isinstance(examples, (list, tuple)):
            raise ValueError("Invalid examples.")

        if not examples:
            raise ValueError("Examples cannot be empty.")

        results = []

        # Evaluate each response.
        for example in examples:
            if not isinstance(example, dict):
                raise ValueError("Invalid example.")

            if "claims" not in example:
                raise ValueError("Claims are missing.")

            if "evidence" not in example:
                raise ValueError("Evidence is missing.")

            result = self.evaluate_response(
                claims=example["claims"],
                evidence=example["evidence"],
            )

            results.append(result)

        # Aggregate counts across all responses.
        total_claims = sum(result["total_claims"] for result in results)

        supported = sum(result["supported_claims"] for result in results)

        contradicted = sum(result["contradicted_claims"] for result in results)

        unverified = sum(result["unverified_claims"] for result in results)

        return {
            "model": self.model_name,
            "total_responses": len(results),
            "total_claims": total_claims,
            "supported_claims": supported,
            "contradicted_claims": contradicted,
            "unverified_claims": unverified,
            "supported_rate": supported / total_claims,
            "contradiction_rate": contradicted / total_claims,
            "unverified_rate": unverified / total_claims,
            "risk_score": (contradicted + unverified) / total_claims,
            "results": results,
        }
