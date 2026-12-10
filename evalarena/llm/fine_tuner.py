
import math

from time import perf_counter
from collections.abc import Callable

import torch

from torch.utils.data import DataLoader


class LanguageModelFineTuner:

    def __init__(self, pretrained_model):

        # Make sure the pretrained model is ready.
        if not pretrained_model.is_loaded():
            raise RuntimeError("Load the model first.")

        self.pretrained_model = pretrained_model
        self.model = pretrained_model.model
        self.tokenizer = pretrained_model.tokenizer
        self.device = pretrained_model.device

    def configure_trainable_layers(self, num_layers=1):

        # Get the GPT-2 Transformer blocks.
        blocks = self.model.transformer.h

        # Check the number of layers.
        if type(num_layers) is not int:
            raise ValueError("num_layers must be an integer.")

        if not 1 <= num_layers <= len(blocks):
            raise ValueError("Invalid number of layers.")

        # Freeze every model parameter.
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        # Unfreeze the selected final blocks.
        for block in blocks[-num_layers:]:
            for parameter in block.parameters():
                parameter.requires_grad = True

        # Unfreeze the final normalization layer.
        for parameter in self.model.transformer.ln_f.parameters():
            parameter.requires_grad = True

        return self.get_parameter_info()

    def get_parameter_info(self):

        # Count all parameters.
        total = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        # Count trainable parameters.
        trainable = sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "frozen_parameters": total - trainable,
            "trainable_percentage": trainable / total * 100,
        }

    def evaluate(self, dataset, batch_size=2):

        # Check evaluation settings.
        if len(dataset) == 0:
            raise ValueError("Dataset cannot be empty.")

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size.")

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
        )

        # Disable training behavior.
        self.model.eval()

        total_loss = 0.0
        total_tokens = 0

        with torch.inference_mode():

            for batch in loader:

                # Move data to the model device.
                batch = {
                    key: value.to(self.device)
                    for key, value in batch.items()
                }

                # Count valid next-token targets.
                # Count valid next-token targets.
                valid_tokens = (
                    batch["labels"][:, 1:] != -100
                ).sum().item()

                if valid_tokens == 0:
                    continue

                # Calculate prediction loss.
                output = self.model(
                    **batch,
                    use_cache=False,
                )

                total_loss += (
                    output.loss.item() * valid_tokens
                )

                total_tokens += valid_tokens

        if total_tokens == 0:
            raise ValueError("No valid evaluation tokens.")

        # Calculate average token loss.
        average_loss = total_loss / total_tokens

        # Calculate perplexity safely.
        perplexity = (
            math.exp(average_loss)
            if average_loss < 709
            else float("inf")
        )

        return {
            "loss": average_loss,
            "perplexity": perplexity,
            "evaluated_tokens": total_tokens,
        }

    def fine_tune(
        self,
        train_dataset,
        validation_dataset,
        epochs=3,
        batch_size=2,
        learning_rate=0.0001,
        num_layers=1,
        seed=42,
        progress_callback: Callable[[int, int], None] | None = None,
    ):

        # Check training settings.
        if type(epochs) is not int or epochs < 1:
            raise ValueError("Invalid number of epochs.")

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size.")

        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid learning rate.")

        if len(train_dataset) == 0:
            raise ValueError("Training dataset cannot be empty.")

        if len(validation_dataset) == 0:
            raise ValueError("Validation dataset cannot be empty.")

        # Make training more reproducible.
        torch.manual_seed(seed)

        # Freeze unnecessary model layers.
        parameter_info = self.configure_trainable_layers(
            num_layers=num_layers
        )

        # Measure performance before training.
        before = self.evaluate(
            validation_dataset,
            batch_size=batch_size,
        )

        # Prepare training batches.
        loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        # Optimize only trainable parameters.
        optimizer = torch.optim.AdamW(
            (
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ),
            lr=learning_rate,
        )

        history = {
            "train_loss": [],
            "validation_loss": [],
            "validation_perplexity": [],
        }

        start = perf_counter()

        # Start the training loop.
        for epoch in range(epochs):

            self.model.train()

            total_loss = 0.0
            total_tokens = 0

            for batch in loader:

                # Move the batch to the model device.
                batch = {
                    key: value.to(self.device)
                    for key, value in batch.items()
                }

                valid_tokens = (
                    batch["labels"][:, 1:] != -100
                ).sum().item()

                if valid_tokens == 0:
                    continue

                # Clear previous gradients.
                optimizer.zero_grad(set_to_none=True)

                # Run the forward pass.
                output = self.model(
                    **batch,
                    use_cache=False,
                )

                loss = output.loss

                # Stop if training becomes unstable.
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss.")

                # Calculate gradients.
                loss.backward()

                # Prevent excessively large gradients.
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0,
                )

                # Update trainable parameters.
                optimizer.step()

                total_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens

            if total_tokens == 0:
                raise ValueError("No valid training tokens.")

            # Calculate average training loss.
            train_loss = total_loss / total_tokens

            # Evaluate the model after this epoch.
            validation = self.evaluate(
                validation_dataset,
                batch_size=batch_size,
            )

            history["train_loss"].append(train_loss)

            history["validation_loss"].append(
                validation["loss"]
            )

            history["validation_perplexity"].append(
                validation["perplexity"]
            )
            if progress_callback is not None:
                progress_callback(epoch + 1, epochs)

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Validation Loss: {validation['loss']:.4f}"
            )

        training_time = perf_counter() - start

        # Measure final validation performance.
        after = self.evaluate(
            validation_dataset,
            batch_size=batch_size,
        )

        # Calculate the validation loss improvement.
        improvement = before["loss"] - after["loss"]

        return {
            "before": before,
            "after": after,
            "history": history,
            "parameter_info": parameter_info,
            "training_time": training_time,
            "epochs_trained": epochs,
            "loss_improvement": improvement,
            "improved": improvement > 0,
        }

    def save_model(self, output_directory):

        # Save the fine-tuned model parameters.
        self.model.save_pretrained(
            output_directory,
            safe_serialization=True,
        )

        # Save the matching tokenizer.
        self.tokenizer.save_pretrained(
            output_directory
        )

        return str(output_directory)
