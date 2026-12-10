
import torch
import torch.nn as nn

from evalarena.llm.attention import ScaledDotProductAttention


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads=4):
        super().__init__()

        # Check the embedding dimension.
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")

        # Check the number of heads.
        if num_heads < 1:
            raise ValueError("num_heads must be positive.")

        # Each head must have the same size.
        if embedding_dim % num_heads != 0:
            raise ValueError(
                "embedding_dim must be divisible by num_heads."
            )

        # Save the model settings.
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Create trainable query, key and value layers.
        self.query_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        self.key_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        self.value_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        # Reuse our attention mechanism.
        self.attention = ScaledDotProductAttention()

        # Combine information from all heads.
        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

    def split_heads(self, x):

        batch_size, sequence_length, _ = x.shape

        # Split the embedding into smaller heads.
        x = x.reshape(
            batch_size,
            sequence_length,
            self.num_heads,
            self.head_dim,
        )

        # Move the heads before the sequence dimension.
        return x.transpose(1, 2)

    def combine_heads(self, x):

        batch_size, _, sequence_length, _ = x.shape

        # Move the sequence dimension back.
        x = x.transpose(1, 2).contiguous()

        # Combine all heads into one embedding.
        return x.reshape(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

    def forward(self, x, mask=None):

        # Check the input shape.
        if x.ndim != 3:
            raise ValueError(
                "Input must have shape "
                "(batch, sequence, embedding_dim)."
            )

        # Check the embedding size.
        if x.shape[-1] != self.embedding_dim:
            raise ValueError("Invalid embedding dimension.")

        # Create query, key and value vectors.
        query = self.query_projection(x)
        key = self.key_projection(x)
        value = self.value_projection(x)

        # Split each representation into multiple heads.
        query = self.split_heads(query)
        key = self.split_heads(key)
        value = self.split_heads(value)

        # Add a head dimension to a batch-specific mask.
        if mask is not None and mask.ndim == 3:
            mask = mask.unsqueeze(1)

        # Calculate attention for all heads.
        output, weights = self.attention(
            query,
            key,
            value,
            mask=mask,
        )

        # Combine the results from all heads.
        output = self.combine_heads(output)

        # Apply the final trainable projection.
        output = self.output_projection(output)

        # Find positions with at least one allowed head.
        valid_rows = (
            weights.sum(dim=-1) > 0
        ).any(dim=1).unsqueeze(-1)

        # Keep fully masked positions at zero.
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

        # Prevent tokens from accessing future tokens.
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
