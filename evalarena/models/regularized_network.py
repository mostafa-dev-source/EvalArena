
import torch.nn as nn


class RegularizedIrisNetwork(nn.Module):
    def __init__(self, hidden_size=16, dropout_rate=0.2):
        super().__init__()

        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")

        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be between 0 and 1")

        self.hidden = nn.Linear(4, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.output = nn.Linear(hidden_size, 3)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        return x
