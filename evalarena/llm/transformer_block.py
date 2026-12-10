
import torch.nn as nn

from evalarena.llm.multi_head_attention import MultiHeadAttention
from evalarena.llm.feed_forward import FeedForwardNetwork


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads=4,
        hidden_dim=None,
        dropout=0.1,
    ):
        super().__init__()

        # Reuse our multi-head attention.
        self.attention = MultiHeadAttention(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
        )

        # Create the feed-forward network.
        self.feed_forward = FeedForwardNetwork(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        # Create normalization layers.
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)

        # Create attention output dropout.
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):

        # Normalize before attention.
        normalized = self.norm1(x)

        # Calculate multi-head attention.
        attention_output, weights = self.attention(
            normalized,
            mask=mask,
        )

        # Add the first residual connection.
        x = x + self.dropout(attention_output)

        # Normalize before the feed-forward network.
        normalized = self.norm2(x)

        # Process each token.
        feed_forward_output = self.feed_forward(normalized)

        # Add the second residual connection.
        x = x + feed_forward_output

        return x, weights
