
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim=32, padding_idx=0):
        super().__init__()

        # Check vocabulary size.
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive.")

        # Check vector size.
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")

        # Check the padding token ID.
        if not 0 <= padding_idx < vocab_size:
            raise ValueError("Invalid padding index.")

        # Save the embedding settings.
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

        # Create a trainable embedding table.
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

    def forward(self, token_ids):

        # Convert token IDs into embedding vectors.
        return self.embedding(token_ids)

    def get_embedding(self, token_id):

        # Check that the token exists.
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Invalid token ID.")

        # Create a tensor containing the token ID.
        token = torch.tensor(
            token_id,
            dtype=torch.long,
            device=self.embedding.weight.device,
        )

        # Return the vector without tracking gradients.
        with torch.no_grad():
            return self.embedding(token)

    def similarity(self, token_id_a, token_id_b):

        # Get the vector for each token.
        vector_a = self.get_embedding(token_id_a)
        vector_b = self.get_embedding(token_id_b)

        # Calculate cosine similarity.
        score = F.cosine_similarity(
            vector_a,
            vector_b,
            dim=0,
        )

        # Return a normal Python number.
        return float(score.item())

    def count_parameters(self):

        # Count all trainable embedding values.
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
