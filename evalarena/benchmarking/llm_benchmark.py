
import math
import statistics

from time import perf_counter

import torch

from evalarena.data.language_dataset import LanguageDataset
from evalarena.llm.fine_tuner import LanguageModelFineTuner
from evalarena.llm.text_generator import TextGenerator


def calculate_latency_statistics(times):

    # Check that measurements exist.
    if not times:
        raise ValueError("Latency measurements cannot be empty.")

    # Check measurement values.
    if any(
        not math.isfinite(value) or value < 0
        for value in times
    ):
        raise ValueError("Invalid latency measurement.")

    # Sort measurements for percentile calculation.
    sorted_times = sorted(times)

    p95_index = math.ceil(
        len(sorted_times) * 0.95
    ) - 1

    return {
        "mean": statistics.mean(times),
        "median": statistics.median(times),
        "p95": sorted_times[p95_index],
        "min": min(times),
        "max": max(times),
        "std": statistics.pstdev(times),
    }


class LLMBenchmark:

    def __init__(self, pretrained_model):

        # Check that the model is loaded.
        if not pretrained_model.is_loaded():
            raise RuntimeError("Load the model first.")

        self.pretrained_model = pretrained_model
        self.model = pretrained_model.model
        self.device = pretrained_model.device

        self.generator = TextGenerator(
            pretrained_model
        )

        self.evaluator = LanguageModelFineTuner(
            pretrained_model
        )

    def _synchronize(self):

        # Wait for GPU operations when using CUDA.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def get_memory_info(self):

        # Count all model parameters.
        parameters = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        # Calculate parameter memory in bytes.
        memory_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.model.parameters()
        )

        # Convert bytes into MiB.
        memory_mb = memory_bytes / (1024 ** 2)

        return {
            "parameters": parameters,
            "parameter_memory_mb": memory_mb,
            "device": str(self.device),
        }

    def benchmark_inference(
        self,
        prompt,
        runs=10,
        warmup_runs=2,
    ):

        # Validate benchmark settings.
        if type(runs) is not int or runs < 1:
            raise ValueError("runs must be positive.")

        if type(warmup_runs) is not int or warmup_runs < 0:
            raise ValueError("Invalid warmup_runs.")

        # Tokenize before measuring inference.
        input_ids = self.pretrained_model.encode(prompt)

        context_length = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if context_length is not None:
            if input_ids.shape[1] > context_length:
                raise ValueError("Prompt exceeds context length.")

        attention_mask = torch.ones_like(input_ids)

        self.model.eval()

        times = []

        with torch.inference_mode():

            # Warm up the model.
            for _ in range(warmup_runs):

                self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )

            # Measure repeated forward passes.
            for _ in range(runs):

                self._synchronize()

                start = perf_counter()

                self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )

                self._synchronize()

                elapsed = perf_counter() - start

                times.append(elapsed)

        # Calculate latency statistics.
        result = calculate_latency_statistics(times)

        result["runs"] = runs
        result["warmup_runs"] = warmup_runs
        result["input_tokens"] = input_ids.shape[1]

        return result

    def benchmark_generation(
        self,
        prompt,
        max_new_tokens=20,
        runs=3,
        warmup_runs=1,
        strategy="greedy",
    ):

        # Validate benchmark settings.
        if type(runs) is not int or runs < 1:
            raise ValueError("runs must be positive.")

        if type(warmup_runs) is not int or warmup_runs < 0:
            raise ValueError("Invalid warmup_runs.")

        # Warm up text generation.
        for _ in range(warmup_runs):

            self.generator.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                strategy=strategy,
            )

        times = []
        speeds = []
        total_tokens = 0

        # Run repeated generation experiments.
        for _ in range(runs):

            self._synchronize()

            start = perf_counter()

            result = self.generator.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                strategy=strategy,
            )

            self._synchronize()

            elapsed = perf_counter() - start

            generated_tokens = result["generated_tokens"]

            speed = (
                generated_tokens / elapsed
                if elapsed > 0
                else 0.0
            )

            times.append(elapsed)
            speeds.append(speed)

            total_tokens += generated_tokens

        total_time = sum(times)

        # Return generation performance.
        return {
            "strategy": strategy,
            "runs": runs,
            "warmup_runs": warmup_runs,
            "total_generated_tokens": total_tokens,
            "mean_generated_tokens": total_tokens / runs,
            "mean_generation_time": statistics.mean(times),
            "p95_generation_time": (
                calculate_latency_statistics(times)["p95"]
            ),
            "mean_tokens_per_second": statistics.mean(speeds),
            "tokens_per_second": (
                total_tokens / total_time
                if total_time > 0
                else 0.0
            ),
        }

    def benchmark_quality(
        self,
        texts,
        max_length=64,
        batch_size=2,
    ):

        # Check the requested context length.
        context_length = getattr(
            self.model.config,
            "max_position_embeddings",
            None,
        )

        if context_length is not None:
            if max_length > context_length:
                raise ValueError(
                    "Dataset exceeds model context length."
                )

        # Prepare the evaluation dataset.
        dataset = LanguageDataset(
            texts=texts,
            tokenizer=self.pretrained_model.tokenizer,
            max_length=max_length,
        )

        # Calculate loss and perplexity.
        return self.evaluator.evaluate(
            dataset,
            batch_size=batch_size,
        )

    def run_benchmark(
        self,
        texts,
        prompt,
        inference_runs=10,
        generation_runs=3,
        max_new_tokens=20,
        max_length=64,
    ):

        # Measure model quality.
        quality = self.benchmark_quality(
            texts=texts,
            max_length=max_length,
        )

        # Measure forward-pass latency.
        inference = self.benchmark_inference(
            prompt=prompt,
            runs=inference_runs,
        )

        # Measure text generation speed.
        generation = self.benchmark_generation(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            runs=generation_runs,
        )

        # Measure parameter memory.
        memory = self.get_memory_info()

        # Combine all benchmark results.
        return {
            "model": self.pretrained_model.model_name,
            "prompt": prompt,
            "quality": quality,
            "inference": inference,
            "generation": generation,
            "memory": memory,
        }


def compare_llm_results(results):

    # At least two models are required.
    if len(results) < 2:
        raise ValueError("At least two models are required.")

    # Define each comparison metric.
    metrics = {
        "loss": ("quality", "loss", False),
        "perplexity": ("quality", "perplexity", False),
        "mean_latency": ("inference", "mean", False),
        "p95_latency": ("inference", "p95", False),
        "generation_speed": (
            "generation",
            "tokens_per_second",
            True,
        ),
        "parameter_memory": (
            "memory",
            "parameter_memory_mb",
            False,
        ),
    }

    winners = {}

    # Find the best model for every metric.
    for metric, settings in metrics.items():

        section, key, higher_is_better = settings

        values = [
            result[section][key]
            for result in results
        ]

        best_value = (
            max(values)
            if higher_is_better
            else min(values)
        )

        # Support ties between models.
        best_models = [
            result["model"]
            for result in results
            if math.isclose(
                result[section][key],
                best_value,
                rel_tol=1e-6,
                abs_tol=1e-12,
            )
        ]

        winners[metric] = {
            "models": best_models,
            "value": best_value,
        }

    # Rank models by evaluation loss.
    ranked = sorted(
        results,
        key=lambda result: result["quality"]["loss"],
    )

    return {
        "results": results,
        "quality_ranking": [
            result["model"]
            for result in ranked
        ],
        "winners": winners,
        "total_models": len(results),
    }
