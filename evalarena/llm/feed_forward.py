
import torch.nn as nn


class FeedForwardNetwork(nn.Module):

    def __init__(
        self,
        embedding_dim,
        hidden_dim=None,
        dropout=0.1,
    ):
        super().__init__()

        # Check the embedding dimension.
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")

        # Expand the embedding size by default.
        if hidden_dim is None:
            hidden_dim = embedding_dim * 4

        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive.")

        if not 0 <= dropout < 1:
            raise ValueError("Invalid dropout rate.")

        # Create the neural network.
        self.network = nn.Sequential(

            # Expand the representation.
            nn.Linear(embedding_dim, hidden_dim),

            # Apply a nonlinear activation.
            nn.GELU(),

            # Return to the original dimension.
            nn.Linear(hidden_dim, embedding_dim),

            # Help reduce overfitting.
            nn.Dropout(dropout),
        )

    def forward(self, x):

        # Process each token independently.
        return self.network(x)
