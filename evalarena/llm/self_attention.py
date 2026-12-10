
import torch
import torch.nn as nn

from evalarena.llm.attention import ScaledDotProductAttention


class SelfAttention(nn.Module):

    def __init__(self, embedding_dim, attention_dim=None):
        super().__init__()

        # Check the embedding size.
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")

        # Use the embedding size by default.
        if attention_dim is None:
            attention_dim = embedding_dim

        # Check the attention size.
        if attention_dim < 1:
            raise ValueError("attention_dim must be positive.")

        # Save the dimensions.
        self.embedding_dim = embedding_dim
        self.attention_dim = attention_dim

        # Learn how to create queries.
        self.query_projection = nn.Linear(
            embedding_dim,
            attention_dim,
        )

        # Learn how to create keys.
        self.key_projection = nn.Linear(
            embedding_dim,
            attention_dim,
        )

        # Learn how to create values.
        self.value_projection = nn.Linear(
            embedding_dim,
            attention_dim,
        )

        # Reuse our previous attention mechanism.
        self.attention = ScaledDotProductAttention()

        # Convert the result back to the embedding size.
        self.output_projection = nn.Linear(
            attention_dim,
            embedding_dim,
        )

    def forward(self, x, mask=None):

        # Check the input shape.
        if x.ndim != 3:
            raise ValueError(
                "Input must have shape "
                "(batch, sequence, embedding_dim)."
            )

        # Check the embedding dimension.
        if x.shape[-1] != self.embedding_dim:
            raise ValueError("Invalid embedding dimension.")

        # Create query, key and value vectors.
        query = self.query_projection(x)
        key = self.key_projection(x)
        value = self.value_projection(x)

        # Calculate attention.
        output, weights = self.attention(
            query,
            key,
            value,
            mask=mask,
        )

        # Project the output back to the original size.
        output = self.output_projection(output)

        # Keep fully masked positions at zero.
        valid_rows = weights.sum(dim=-1, keepdim=True) > 0

        output = output.masked_fill(
            ~valid_rows,
            0.0,
        )

        return output, weights

    @staticmethod
    def create_causal_mask(sequence_length, device=None):

        # Check the sequence length.
        if sequence_length < 1:
            raise ValueError(
                "sequence_length must be positive."
            )

        # Allow tokens to see only themselves and past tokens.
        return torch.tril(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=device,
            )
        )

    def count_parameters(self):

        # Count all trainable parameters.
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
