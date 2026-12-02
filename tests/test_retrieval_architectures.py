import pytest
import torch

from CARSBench.ml.bilstm1d import CARSBenchBiLSTM
from CARSBench.ml.unet1d import CARSBenchUNet1D


@pytest.mark.parametrize(
    "model_class",
    [CARSBenchBiLSTM, CARSBenchUNet1D]
)
def test_model_forward_shape_and_finiteness(model_class):

    torch.manual_seed(11)

    model = model_class().cpu().eval()
    x = torch.randn(2, 1, 1024)

    with torch.inference_mode():
        y = model(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize(
    "model_class",
    [CARSBenchBiLSTM, CARSBenchUNet1D]
)
def test_model_repeated_inference(model_class):

    torch.manual_seed(22)

    model = model_class().cpu().eval()
    x = torch.randn(1, 1, 1024)

    with torch.inference_mode():
        y1 = model(x)
        y2 = model(x)

    torch.testing.assert_close(y1, y2)


@pytest.mark.parametrize(
    "model_class",
    [CARSBenchBiLSTM, CARSBenchUNet1D]
)
def test_model_state_dict_roundtrip(model_class):

    torch.manual_seed(33)

    model = model_class().cpu().eval()
    restored = model_class().cpu().eval()

    restored.load_state_dict(
        model.state_dict(),
        strict=True
    )

    x = torch.randn(1, 1, 1024)

    with torch.inference_mode():
        expected = model(x)
        actual = restored(x)

    torch.testing.assert_close(expected, actual)
