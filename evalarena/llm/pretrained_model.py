
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)


class PretrainedLanguageModel:

    def __init__(
        self,
        model_name="distilbert/distilgpt2",
        device="cpu",
    ):

        # Check the model name.
        if not isinstance(model_name, str):
            raise ValueError("Invalid model name.")

        if not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        # Save the model settings.
        self.model_name = model_name
        self.device = torch.device(device)

        # The model has not been loaded yet.
        self.tokenizer = None
        self.model = None

    def load(self):

        # Download or load the pretrained tokenizer.
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        # Download or load the pretrained model.
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name
        )

        # Move the model to the selected device.
        model = model.to(self.device)

        # Enable evaluation mode.
        model.eval()

        # Save the loaded components.
        self.tokenizer = tokenizer
        self.model = model

        return self

    def is_loaded(self):

        # Check whether both components are ready.
        return (
            self.model is not None
            and self.tokenizer is not None
        )

    def _check_loaded(self):

        # Prevent using an unloaded model.
        if not self.is_loaded():
            raise RuntimeError(
                "Load the model before using it."
            )

    def encode(self, text):

        self._check_loaded()

        # Check the input text.
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        if not text.strip():
            raise ValueError("Text cannot be empty.")

        # Convert text into token IDs.
        tokens = self.tokenizer(
            text,
            return_tensors="pt",
        )

        # Move tokens to the model device.
        return tokens["input_ids"].to(self.device)

    def decode(self, token_ids):

        self._check_loaded()

        # Convert token IDs back into text.
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )

    def predict_next_token(self, text, top_k=5):

        self._check_loaded()

        # Check the number of predictions.
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        # Convert text into tokens.
        input_ids = self.encode(text)

        # Check the model context length.
        max_length = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if max_length is not None:
            if input_ids.shape[1] > max_length:
                raise ValueError("Input exceeds model context length.")

        with torch.inference_mode():

            # Run the pretrained model.
            output = self.model(
                input_ids=input_ids
            )

            # Get the final token prediction scores.
            logits = output.logits[0, -1]

            # Convert scores into probabilities.
            probabilities = torch.softmax(
                logits.float(),
                dim=-1,
            )

            # Prevent requesting too many tokens.
            top_k = min(
                top_k,
                probabilities.numel(),
            )

            # Find the highest-scoring tokens.
            scores, token_ids = torch.topk(
                probabilities,
                k=top_k,
            )

        predictions = []

        # Convert predictions into readable results.
        for score, token_id in zip(scores, token_ids):

            token_id = token_id.item()

            predictions.append({
                "token_id": token_id,
                "token": self.decode([token_id]),
                "probability": score.item(),
            })

        return predictions

    def count_parameters(self):

        self._check_loaded()

        # Count all model parameters.
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

    def get_model_info(self):

        self._check_loaded()

        # Read the model architecture settings.
        config = self.model.config

        # Calculate parameter memory in bytes.
        memory_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.model.parameters()
        )

        return {
            "model_name": self.model_name,
            "model_type": config.model_type,
            "vocab_size": config.vocab_size,
            "embedding_dim": config.hidden_size,
            "num_layers": config.num_hidden_layers,
            "num_heads": config.num_attention_heads,
            "max_sequence_length": getattr(
                config,
                "max_position_embeddings",
                None,
            ),
            "parameters": self.count_parameters(),
            "parameter_memory_mb": (
                memory_bytes / (1024 ** 2)
            ),
            "device": str(self.device),
        }
