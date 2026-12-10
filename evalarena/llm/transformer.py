
import torch
import torch.nn as nn

from evalarena.llm.embeddings import TokenEmbedding
from evalarena.llm.positional_embedding import PositionalEmbedding
from evalarena.llm.transformer_block import TransformerBlock
from evalarena.llm.multi_head_attention import MultiHeadAttention


class MiniTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        num_heads=4,
        num_layers=2,
        max_sequence_length=128,
        hidden_dim=None,
        dropout=0.1,
        padding_idx=0,
    ):
        super().__init__()

        # Check the number of Transformer blocks.
        if num_layers < 1:
            raise ValueError("num_layers must be positive.")

        # Save the model settings.
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_sequence_length = max_sequence_length
        self.padding_idx = padding_idx

        # Convert token IDs into vectors.
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
        )

        # Add information about token positions.
        self.position_embedding = PositionalEmbedding(
            max_sequence_length=max_sequence_length,
            embedding_dim=embedding_dim,
        )

        # Create multiple Transformer blocks.
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        # Normalize the final representation.
        self.final_norm = nn.LayerNorm(embedding_dim)

        # Predict scores for every vocabulary token.
        self.output_layer = nn.Linear(
            embedding_dim,
            vocab_size,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, token_ids, return_attention=False):

        # Check the input shape.
        if token_ids.ndim != 2:
            raise ValueError(
                "Input must have shape (batch, sequence)."
            )

        if token_ids.dtype != torch.long:
            raise ValueError("Token IDs must use torch.long.")

        sequence_length = token_ids.shape[1]

        # Check the context length.
        if not 1 <= sequence_length <= self.max_sequence_length:
            raise ValueError("Invalid sequence length.")

        # Create a causal attention mask.
        causal_mask = MultiHeadAttention.create_causal_mask(
            sequence_length,
            device=token_ids.device,
        )

        # Find tokens that are not padding.
        valid_tokens = token_ids != self.padding_idx

        # Prevent attention to padding and future tokens.
        mask = (
            causal_mask.unsqueeze(0)
            & valid_tokens.unsqueeze(1)
            & valid_tokens.unsqueeze(2)
        )

        # Convert token IDs into vectors.
        x = self.token_embedding(token_ids)

        # Add position information.
        x = self.position_embedding(x)

        x = self.dropout(x)

        # Store attention weights for inspection.
        attention_weights = []

        # Process the sequence through every block.
        for block in self.blocks:

            x, weights = block(x, mask=mask)

            if return_attention:
                attention_weights.append(weights)

        # Normalize the final vectors.
        x = self.final_norm(x)

        # Calculate vocabulary prediction scores.
        logits = self.output_layer(x)

        # Clear predictions at padding positions.
        logits = logits.masked_fill(
            ~valid_tokens.unsqueeze(-1),
            0.0,
        )

        if return_attention:
            return logits, attention_weights

        return logits

    def count_parameters(self):

        # Count all trainable parameters.
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
