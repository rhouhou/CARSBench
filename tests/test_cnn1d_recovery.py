
import torch
import pytest

from CARSBench.ml.cnn1d import (
    CARSBenchCNN1D,
    ResidualDilatedBlock
)


@pytest.mark.parametrize("dilation", [1, 2, 4, 8])
def test_residual_block_preserves_shape(dilation):

    block = ResidualDilatedBlock(
        channels=24,
        dilation=dilation
    )

    x = torch.randn(2, 24, 1024)

    with torch.no_grad():
        y = block(x)

    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_model_parameter_count():

    model = CARSBenchCNN1D()

    count = sum(
        p.numel() for p in model.parameters()
    )

    assert count == 23497


def test_model_forward():

    model = CARSBenchCNN1D().eval()

    x = torch.randn(2, 1, 1024)

    with torch.no_grad():
        y = model(x)

    assert y.shape == (2, 1, 1024)
    assert torch.isfinite(y).all()
    assert torch.all(y >= 0)


def test_model_state_dictionary():

    model = CARSBenchCNN1D()

    state = model.state_dict()

    assert "input_conv.weight" in state
    assert "output_conv.weight" in state

    for i in range(4):
        assert f"residual_blocks.{i}.conv1.weight" in state
        assert f"residual_blocks.{i}.conv2.weight" in state

    assert len(state) == 20


def test_output_activation():

    model = CARSBenchCNN1D()

    assert isinstance(
        model.output_activation,
        torch.nn.Softplus
    )
