
import torch
import torch.nn as nn


class PositionalEmbedding(nn.Module):

    def __init__(self, max_sequence_length, embedding_dim):
        super().__init__()

        # Check the model settings.
        if max_sequence_length < 1:
            raise ValueError(
                "max_sequence_length must be positive."
            )

        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")

        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim

        # Create trainable position vectors.
        self.embedding = nn.Embedding(
            max_sequence_length,
            embedding_dim,
        )

    def forward(self, x):

        # Check the input shape.
        if x.ndim != 3:
            raise ValueError("Input must have three dimensions.")

        if x.shape[-1] != self.embedding_dim:
            raise ValueError("Invalid embedding dimension.")

        sequence_length = x.shape[1]

        # Check the sequence length.
        if not 1 <= sequence_length <= self.max_sequence_length:
            raise ValueError("Invalid sequence length.")

        # Create position IDs.
        positions = torch.arange(
            sequence_length,
            device=x.device,
        )

        # Convert positions into vectors.
        position_vectors = self.embedding(positions)

        # Add position information to token embeddings.
        return x + position_vectors.unsqueeze(0)
