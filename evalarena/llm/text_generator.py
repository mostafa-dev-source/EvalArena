
import math
from time import perf_counter

import torch


class TextGenerator:

    def __init__(self, pretrained_model):

        # Check that the model is loaded.
        if not pretrained_model.is_loaded():
            raise RuntimeError("Load the model first.")

        # Reuse the pretrained model and tokenizer.
        self.pretrained_model = pretrained_model
        self.model = pretrained_model.model
        self.tokenizer = pretrained_model.tokenizer
        self.device = pretrained_model.device

    def generate(
        self,
        prompt,
        max_new_tokens=30,
        strategy="greedy",
        temperature=1.0,
        top_k=50,
        top_p=0.9,
        seed=None,
    ):

        # Check the prompt.
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        # Check the generation length.
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive.")

        # Check the generation strategy.
        valid_strategies = (
            "greedy",
            "temperature",
            "top_k",
            "top_p",
        )

        if strategy not in valid_strategies:
            raise ValueError("Invalid generation strategy.")

        # Check the temperature.
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive.")

        # Check Top-K.
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be positive.")

        # Check Top-P.
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be between 0 and 1.")

        # Convert the prompt into tokens.
        input_ids = self.pretrained_model.encode(prompt)

        input_length = input_ids.shape[1]

        # Check the model context length.
        context_length = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if context_length is not None:
            if input_length + max_new_tokens > context_length:
                raise ValueError(
                    "Generation exceeds model context length."
                )

        # Get the end-of-text token.
        eos_token_id = self.tokenizer.eos_token_id

        # Use EOS as padding when no padding token exists.
        pad_token_id = self.tokenizer.pad_token_id

        if pad_token_id is None:
            pad_token_id = eos_token_id

        # Configure text generation.
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": strategy != "greedy",
            "num_beams": 1,
            "pad_token_id": pad_token_id,
            "eos_token_id": eos_token_id,
            "use_cache": True,
        }

        # Configure sampling strategies.
        if strategy != "greedy":

            generation_kwargs["temperature"] = temperature

            # Disable filters unless selected.
            generation_kwargs["top_k"] = 0
            generation_kwargs["top_p"] = 1.0

            if strategy == "top_k":
                generation_kwargs["top_k"] = top_k

            elif strategy == "top_p":
                generation_kwargs["top_p"] = top_p

        # Make sampling reproducible when requested.
        if seed is not None:
            torch.manual_seed(seed)

        # Enable evaluation mode.
        self.model.eval()

        # Start measuring generation time.
        start = perf_counter()

        with torch.inference_mode():

            # Generate new tokens.
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                **generation_kwargs,
            )

        # Calculate generation time.
        generation_time = perf_counter() - start

        # Extract only the newly generated tokens.
        new_token_ids = output_ids[0, input_length:]

        generated_tokens = new_token_ids.numel()

        # Convert all tokens into text.
        full_text = self.tokenizer.decode(
            output_ids[0].tolist(),
            skip_special_tokens=True,
        )

        # Decode only the generated continuation.
        generated_text = self.tokenizer.decode(
            new_token_ids.tolist(),
            skip_special_tokens=True,
        )

        # Calculate generation speed.
        tokens_per_second = (
            generated_tokens / generation_time
            if generation_time > 0
            else 0.0
        )

        # Return generation results and performance.
        return {
            "prompt": prompt,
            "strategy": strategy,
            "full_text": full_text,
            "generated_text": generated_text,
            "input_tokens": input_length,
            "generated_tokens": generated_tokens,
            "total_tokens": input_length + generated_tokens,
            "generation_time": generation_time,
            "tokens_per_second": tokens_per_second,
        }

    def compare_strategies(
        self,
        prompt,
        max_new_tokens=30,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        seed=42,
    ):

        results = []

        # Compare all four generation strategies.
        for strategy in (
            "greedy",
            "temperature",
            "top_k",
            "top_p",
        ):

            result = self.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                strategy=strategy,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )

            results.append(result)

        return results
