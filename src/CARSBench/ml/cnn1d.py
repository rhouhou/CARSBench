
import torch
import torch.nn as nn


class ResidualDilatedBlock(nn.Module):

    def __init__(self, channels=24, dilation=1):
        super().__init__()

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=7,
            padding=3*dilation,
            dilation=dilation
        )

        self.activation = nn.GELU()

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

    def forward(self, x):

        residual = self.conv1(x)
        residual = self.activation(residual)
        residual = self.conv2(residual)

        return x + 0.2 * residual


class CARSBenchCNN1D(nn.Module):

    def __init__(self):
        super().__init__()

        self.input_conv = nn.Conv1d(
            1, 24,
            kernel_size=9,
            padding=4
        )

        self.input_activation = nn.GELU()

        self.residual_blocks = nn.Sequential(
            *[
                ResidualDilatedBlock(
                    channels=24,
                    dilation=d
                )
                for d in [1, 2, 4, 8]
            ]
        )

        self.output_conv = nn.Conv1d(
            24, 1,
            kernel_size=1
        )

        self.output_activation = nn.Softplus()

    def forward(self, x):

        x = self.input_conv(x)
        x = self.input_activation(x)
        x = self.residual_blocks(x)
        x = self.output_conv(x)

        return self.output_activation(x)


__all__ = [
    "ResidualDilatedBlock",
    "CARSBenchCNN1D"
]
