
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, query, key, value, mask=None):

        # Check that all inputs contain sequences and vectors.
        if any(x.ndim < 2 for x in (query, key, value)):
            raise ValueError("Inputs must have at least two dimensions.")

        # Query and key must have the same vector size.
        if query.shape[-1] != key.shape[-1]:
            raise ValueError("Query and key dimensions must match.")

        # Every key must have a corresponding value.
        if key.shape[-2] != value.shape[-2]:
            raise ValueError("Key and value lengths must match.")

        # Get the size of each key vector.
        d_k = key.shape[-1]

        if d_k == 0:
            raise ValueError("Key dimension must be positive.")

        if key.shape[-2] == 0:
            raise ValueError("Key sequence cannot be empty.")

        # Compare every query with every key.
        scores = torch.matmul(
            query,
            key.transpose(-2, -1),
        )

        # Keep large scores from making softmax unstable.
        scores = scores / math.sqrt(d_k)

        # Optionally block attention to certain tokens.
        if mask is not None:

            # True means allowed, False means blocked.
            mask = mask.to(
                device=scores.device,
                dtype=torch.bool,
            )

            # Expand the mask to match the scores.
            mask = torch.broadcast_to(mask, scores.shape)

            # Blocked tokens receive a very low score.
            scores = scores.masked_fill(
                ~mask,
                torch.finfo(scores.dtype).min,
            )

        # Convert scores into attention weights.
        attention_weights = F.softmax(
            scores,
            dim=-1,
        )

        # Make sure blocked tokens receive zero attention.
        if mask is not None:
            attention_weights = attention_weights.masked_fill(
                ~mask,
                0.0,
            )

        # Combine values using the attention weights.
        output = torch.matmul(
            attention_weights,
            value,
        )

        # Return the output and attention weights.
        return output, attention_weights
