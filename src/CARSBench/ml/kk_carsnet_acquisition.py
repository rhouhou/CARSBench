import math

import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_MEAN = 1.000867663625782
INPUT_STD = 0.14898341368923718
TARGET_STD = 0.045106746202851766

SPECTRAL_LENGTH = 1024
KK_PADDING = 1024
AXIS_SPACING = 2800.0 / 1023.0
PSF_FWHM = 11.5


def padded_kk(imaginary, padding=KK_PADDING):
    """
    Real susceptibility = -Hilbert(imaginary).

    The FFT uses zero-padding on both sides.
    This is a finite-window approximation.
    """
    assert imaginary.ndim == 2
    assert imaginary.shape[1] == SPECTRAL_LENGTH

    extended = F.pad(imaginary, (padding, padding), mode="constant", value=0.0)

    length = extended.shape[-1]

    frequency = torch.fft.fftfreq(length, device=extended.device)

    multiplier = (-1j * torch.sign(frequency)).to(
        torch.complex128 if extended.dtype == torch.float64 else torch.complex64
    )

    multiplier[0] = 0

    if length % 2 == 0:
        multiplier[length // 2] = 0

    transformed = torch.fft.ifft(
        torch.fft.fft(extended, dim=-1) * multiplier, dim=-1
    ).real

    return -transformed[:, padding : padding + SPECTRAL_LENGTH]


def gaussian_psf_batch(signal, fwhm=PSF_FWHM):
    """
    Fixed Gaussian PSF with SciPy-compatible
    reflect boundaries.

    Differentiable with respect to signal.
    """
    sigma = float(fwhm) / (2 * math.sqrt(2 * math.log(2))) / AXIS_SPACING

    radius = int(4.0 * sigma + 0.5)

    offsets = torch.arange(-radius, radius + 1, device=signal.device)

    weights = torch.exp(-0.5 * (offsets.to(signal.dtype) / sigma).square())

    weights = weights / weights.sum()

    length = signal.shape[-1]

    positions = torch.arange(length, device=signal.device)[:, None] + offsets[None, :]

    positions = torch.remainder(positions, 2 * length)

    positions = torch.where(positions < length, positions, 2 * length - positions - 1)

    return (signal[:, positions] * weights[None, None, :]).sum(dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()

        self.conv1 = nn.Conv1d(
            channels, channels, kernel_size=9, dilation=dilation, padding=4 * dilation
        )

        self.norm1 = nn.GroupNorm(8, channels)

        self.conv2 = nn.Conv1d(
            channels, channels, kernel_size=9, dilation=dilation, padding=4 * dilation
        )

        self.norm2 = nn.GroupNorm(8, channels)

    def forward(self, x):
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return x + 0.2 * F.silu(h)


class KKCARSNet(nn.Module):
    """
    Inputs:
        measured CARS spectrum [B,1024]
        observation mask [B,1024]

    Outputs:
        Raman spectrum
        real resonant susceptibility
        clean CARS intensity
        reconstructed expected CARS measurement
        estimated instrument envelope
        estimated electronic baseline

    No oracle metadata is used.
    """

    def __init__(self, channels=48, knots=16):
        super().__init__()

        self.channels = channels
        self.knots = knots

        self.input_conv = nn.Conv1d(2, channels, kernel_size=9, padding=4)

        self.blocks = nn.Sequential(
            *[ResidualBlock(channels, dilation) for dilation in (1, 2, 4, 8, 4, 2)]
        )

        self.raman_head = nn.Conv1d(channels, 1, kernel_size=1)

        # Two smooth nuisance signals:
        # channel 0: envelope
        # channel 1: electronic baseline
        self.nuisance_head = nn.Conv1d(channels, 2, kernel_size=1)

        nn.init.normal_(self.raman_head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.raman_head.bias, -1.5)

        nn.init.zeros_(self.nuisance_head.weight)
        nn.init.zeros_(self.nuisance_head.bias)

    def forward(self, spectrum, observation_mask):

        assert spectrum.ndim == 2
        assert spectrum.shape[-1] == SPECTRAL_LENGTH
        assert observation_mask.shape == spectrum.shape

        mask = observation_mask.to(spectrum.dtype)

        normalized = (spectrum - INPUT_MEAN) / INPUT_STD

        normalized = normalized * mask

        features = torch.stack([normalized, mask], dim=1)

        features = F.silu(self.input_conv(features))

        features = self.blocks(features)

        raw_raman = self.raman_head(features).squeeze(1)

        # Nonnegative Raman representation.
        raman = TARGET_STD * F.softplus(raw_raman)

        real = padded_kk(raman)

        clean = (1.0 + real).square() + raman.square()

        # Nuisance estimates have only 16 control
        # points, limiting their spectral bandwidth.
        pooled = F.adaptive_avg_pool1d(features, self.knots)

        nuisance_knots = self.nuisance_head(pooled)

        nuisance = F.interpolate(
            nuisance_knots, size=SPECTRAL_LENGTH, mode="linear", align_corners=True
        )

        # Bounded envelope and electronic baseline.
        envelope = 1.0 + 0.35 * torch.tanh(nuisance[:, 0])

        baseline = 0.04 * torch.tanh(nuisance[:, 1])

        blurred = gaussian_psf_batch(clean)

        # Provisional acquisition order.
        predicted_cars = blurred * envelope + baseline

        return {
            "raman": raman,
            "real": real,
            "clean": clean,
            "cars": predicted_cars,
            "envelope": envelope,
            "baseline": baseline,
        }


def physics_informed_losses(
    predictions, measured, target, observation_mask, noise_scale=0.0272
):
    """
    Returns supervised, physics, nuisance-prior losses.

    No reference envelope, baseline, PSF or
    resonant metadata is required.
    """

    mask = observation_mask.to(measured.dtype)

    supervised = (
        (predictions["raman"] / TARGET_STD - target / TARGET_STD).square()
    ).mean()

    residual = (predictions["cars"] - measured) / noise_scale

    physics = (residual.square() * mask).sum() / mask.sum().clamp_min(1.0)

    envelope_prior = ((predictions["envelope"] - 1.0) / 0.35).square().mean()

    baseline_prior = (predictions["baseline"] / 0.04).square().mean()

    nuisance_prior = envelope_prior + baseline_prior

    return supervised, physics, nuisance_prior
