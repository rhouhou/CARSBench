import torch
from torch import nn


class CARSBenchBiLSTM(nn.Module):
    """
    Bidirectional LSTM for pointwise CARS-to-Raman retrieval.

    Input:  (batch, 1, spectral_points)
    Output: (batch, 1, spectral_points)

    Output is unconstrained.
    """

    def __init__(self, hidden_size=32, num_layers=2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )

        self.output_projection = nn.Linear(
            2 * hidden_size, 1
        )

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(
                "Expected input shape (batch, 1, points)"
            )

        sequence = x.transpose(1, 2).contiguous()

        sequence, _ = self.lstm(sequence)

        output = self.output_projection(sequence)

        return output.transpose(1, 2).contiguous()
