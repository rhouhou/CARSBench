import numpy as np
import pytest


@pytest.fixture
def preprocessing():
    pytest.importorskip("torch")

    from CARSBench.ml import v1_preprocessing

    return v1_preprocessing


@pytest.fixture
def spectra():
    rng = np.random.default_rng(42)

    x = rng.uniform(0.6, 1.4, size=(2, 1024)).astype(np.float32)

    y = rng.uniform(0, 0.2, size=x.shape).astype(np.float32)

    mask = np.ones_like(x)
    mask[1, 300:800] = 0

    x[mask == 0] = 0

    return x, y, mask


@pytest.mark.parametrize(
    "source",
    ["A_typical", "H_biochemical_source"],
)
@pytest.mark.parametrize(
    "name",
    ["cnn", "bilstm", "unet", "vector8", "kk_supervised", "kk_physics"],
)
def test_historical_preprocessing(preprocessing, spectra, source, name):
    x, y, mask = spectra

    p = preprocessing.prepare_v1_batch(
        x,
        mask,
        model_name=name,
        source_domain=source,
        target=y,
    )

    norm = preprocessing.get_normalization(source)

    if name.startswith("kk_"):

        assert len(p.model_args) == 2

        np.testing.assert_array_equal(p.model_args[0], x)

        np.testing.assert_array_equal(p.model_args[1], mask)

        np.testing.assert_array_equal(p.target, y)

        assert p.prediction_units == "physical"

    else:

        assert len(p.model_args) == 1

        expected_x = (
            (x - np.float32(norm.input_mean)) / np.float32(norm.input_std)
        ).astype(np.float32)

        expected_y = (y / np.float32(norm.target_std)).astype(np.float32)

        if name != "vector8":
            expected_x = expected_x[:, None, :]

        np.testing.assert_array_equal(p.model_args[0], expected_x)

        np.testing.assert_array_equal(p.target, expected_y)

        assert p.prediction_units == "scaled"

        # Historical conventional models did not receive
        # an explicit mask. Do not silently modify this.
        assert np.all(p.target >= 0)

    restored = preprocessing.prediction_to_physical(p.target, p)

    np.testing.assert_allclose(restored, y, rtol=2e-7, atol=1e-8)


@pytest.mark.parametrize(
    "source",
    ["A_typical", "H_biochemical_source"],
)
@pytest.mark.parametrize(
    "name",
    ["cnn", "bilstm", "unet", "kk_supervised", "kk_physics"],
)
def test_actual_model_forward(preprocessing, spectra, source, name):
    import importlib

    torch = pytest.importorskip("torch")

    from CARSBench.ml.bilstm1d import CARSBenchBiLSTM
    from CARSBench.ml.cnn1d import CARSBenchCNN1D
    from CARSBench.ml.unet1d import CARSBenchUNet1D

    x, y, mask = spectra

    prepared = preprocessing.prepare_v1_batch(
        x,
        mask,
        model_name=name,
        source_domain=source,
        target=y,
    )

    constructors = {
        "cnn": CARSBenchCNN1D,
        "bilstm": CARSBenchBiLSTM,
        "unet": CARSBenchUNet1D,
    }

    if name.startswith("kk_"):

        module_name = (
            "kk_carsnet_acquisition"
            if source == "A_typical"
            else "kk_carsnet_chemistry"
        )

        module = importlib.import_module(f"CARSBench.ml.{module_name}")

        norm = prepared.normalization

        assert module.INPUT_MEAN == norm.input_mean
        assert module.INPUT_STD == norm.input_std
        assert module.TARGET_STD == norm.target_std

        model = module.KKCARSNet()

    else:

        model = constructors[name]()

    model.eval()

    args = tuple(torch.from_numpy(value) for value in prepared.model_args)

    with torch.no_grad():

        prediction = model(*args)

        if isinstance(prediction, dict):
            prediction = prediction["raman"]

    assert torch.isfinite(prediction).all()

    prediction = preprocessing.prediction_to_physical(
        prediction.detach().cpu().numpy(),
        prepared,
    )

    assert prediction.shape == y.shape

    if name == "cnn" or name.startswith("kk_"):
        assert np.all(prediction >= 0)


def test_reject_mean_centered_targets(preprocessing, spectra):
    x, y, mask = spectra

    with pytest.raises(ValueError, match="nonnegative"):

        preprocessing.prepare_v1_batch(
            x,
            mask,
            model_name="cnn",
            source_domain="A_typical",
            target=y - y.mean(),
        )


def test_reject_incompatible_spectral_length(preprocessing, spectra):
    x, _, mask = spectra

    with pytest.raises(ValueError, match="1024"):

        preprocessing.prepare_v1_batch(
            x[:, :512],
            mask[:, :512],
            model_name="unet",
            source_domain="A_typical",
        )


def test_reject_unknown_training_source(preprocessing, spectra):
    x, _, mask = spectra

    with pytest.raises(ValueError, match="training source"):

        preprocessing.prepare_v1_batch(
            x,
            mask,
            model_name="cnn",
            source_domain="F_window_shift",
        )


def test_reject_invalid_mask(preprocessing, spectra):
    x, _, mask = spectra

    mask[0, 0] = 0.5

    with pytest.raises(ValueError, match="binary"):

        preprocessing.prepare_v1_batch(
            x,
            mask,
            model_name="kk_physics",
            source_domain="A_typical",
        )


def test_inference_without_targets(preprocessing, spectra):
    x, _, mask = spectra

    prepared = preprocessing.prepare_v1_batch(
        x,
        mask,
        model_name="cnn",
        source_domain="H_biochemical_source",
    )

    assert prepared.target is None
