import numpy as np
import pytest


def test_vector8_historical_contract():
    torch = pytest.importorskip("torch")

    from CARSBench.ml.v1_preprocessing import (
        prediction_to_physical,
        prepare_v1_batch,
    )
    from CARSBench.ml.vector8_v1 import create_vector8

    model = create_vector8().eval()

    assert sum(p.numel() for p in model.parameters()) == 2756352

    assert isinstance(model.sigmoid, torch.nn.Identity)

    x = np.ones((2, 1024), dtype=np.float32)
    mask = np.ones_like(x)
    mask[1, 300:800] = 0

    x[mask == 0] = 0

    batch = prepare_v1_batch(
        x,
        mask,
        model_name="vector8",
        source_domain="A_typical",
    )

    with torch.no_grad():
        pred = model(torch.from_numpy(batch.model_args[0]))

    assert pred.shape == (2, 1024)
    assert torch.isfinite(pred).all()

    physical = prediction_to_physical(pred.numpy(), batch)

    assert physical.shape == (2, 1024)
