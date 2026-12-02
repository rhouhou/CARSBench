# CARSBench

A physics-based simulation and domain-generalization
benchmark for coherent anti-Stokes Raman scattering
(CARS/BCARS) spectral reconstruction.

## Development status

CARSBench is an actively validated research framework.

The historical V1 computational experiments have been
completed, but the complete scientific reproducibility
release remains under development.

Software version: **0.2.0**.

The software version is distinct from the frozen
scientific benchmark designation V1.

## Installation

```bash
git clone https://github.com/rhouhou/CARSBench.git
cd CARSBench
python -m pip install -e .
```

For neural reconstruction models:

```bash
python -m pip install -e ".[ml]"
```

For development and analysis:

```bash
python -m pip install -e ".[dev,analysis]"
```

## Quick start

```python
import CARSBench as cb

train = cb.generate_dataset(
    num_samples=100,
    domain_name="A_typical",
    seed=42,
    split="train",
)

test = cb.generate_dataset(
    num_samples=100,
    domain_name="B_high_res",
    seed=42,
    split="test",
)

print(cb.list_domains())
```

The public API uses independent random streams derived
from the master seed, domain, split, sample index and
random-stream identifier.

Identical requests remain reproducible. Distinct splits
or nonoverlapping sample indices should be used for
independent datasets.

This changes numerical outputs relative to the old API.

For previous public API behavior:

```python
legacy = cb.generate_dataset(
    100, "A_typical", 42, sampling_mode="legacy"
)
```

Legacy mode is not suitable for independent train/test
generation across separately requested domains.

See [API random streams](docs/API_RANDOM_STREAMS.md).

## Benchmark domains

| Identifier | Condition |
|---|---|
| `A_typical` | Reference acquisition |
| `B_high_res` | Higher spectral resolution |
| `C_low_res` | Lower spectral resolution |
| `D_high_noise` | Increased detector noise |
| `E_calibration_shift` | Spectral shift and warp |
| `F_window_shift` | Partial spectral observation |
| `G_system_response_shift` | Instrument response shift |
| `H_biochemical_source` | Source biochemical distribution |
| `I_biochemical_target` | Target biochemical distribution |
| `J_compound_acquisition` | Combined acquisition shift |
| `K_joint_ood` | Combined biochemical and acquisition shift |

The frozen official benchmark comprises 330,000 spectra
across 15 generation jobs, using master dataset seed 42.

| Track | Training | Validation | ID test | OOD test |
|---|---:|---:|---:|---:|
| Acquisition | 100,000 | 10,000 | 10,000 | 70,000 |
| Biochemical | 100,000 | 10,000 | 10,000 | 10,000 |
| Joint OOD | Reuses H | Reuses H | Reuses H | 10,000 |

Final historical neural-network experiments used model
training seeds 11, 22 and 33.

Earlier committed smoke and scale-study results use
different configurations, including seed 101. They
are not the final V1 benchmark results.

## Reconstruction implementations

| Method | Implementation |
|---|---|
| Residual CNN | `CARSBench.ml.cnn1d` |
| BiLSTM | `CARSBench.ml.bilstm1d` |
| U-Net | `CARSBench.ml.unet1d` |
| VECTOR-8 | `CARSBench.ml.vector8_v1` |
| KK-supervised | Domain-specific KKCARSNet |
| KK-physics | Same architecture, physics-informed loss |

The final CNN is the 23,497-parameter residual dilated
model, not the earlier generic CNN baseline.

KKCARSNet uses an explicit observation mask. The
historical conventional models do not.

The frozen model-specific preprocessing contracts are
available in `CARSBench.ml.v1_preprocessing`.

These contracts differ from the legacy preprocessing
pipeline. Historical experiment runners must use the
correct model-specific conventions.

The classical KK and MEM interface loads exact
checksum-verified implementations from a pinned
external prCARS checkout. MEM remains a diagnostic
implementation pending scientific validation.

See:

- [Model contracts](docs/V1_MODEL_CONTRACTS.md)
- [Method provenance](docs/V1_METHOD_PROVENANCE.md)
- [Classical retrieval and VECTOR](docs/V1_CLASSICAL_AND_VECTOR.md)

## Scientific limitations and release status

The active V1 generator uses four class-level
biochemical prototypes and a constant real intrinsic
nonresonant background.

The separate experimental subtype library does not
establish validation of the active V1 generator.

The frozen benchmark includes documented random-seed
collisions. The new public API does not retroactively
correct these historical datasets.

Domain F combines observed-region retrieval and
unobserved-region spectral completion.

The biochemical target domain has substantial spectral
peak overlap with the source distribution.

CRIMSON cross-simulator amplitude compatibility has
not been established.

The original benchmark uses one master dataset seed
and three model training seeds.

Complete training, inference, evaluation and diagnostic
experiment runners, final scientific result tables,
internal paired uncertainty analyses and additional
robustness experiments remain release requirements.

No experimental CARS measurement validation has been
established.

## Tests

```bash
python -m black --check src scripts tests
python -m ruff check src scripts tests
python -m pytest
python scripts/00_smoke_test.py
```

## Documentation

- [Research status](docs/V1_RESEARCH_STATUS.md)
- [Repository guide](docs/REPOSITORY_GUIDE.md)
- [API random streams](docs/API_RANDOM_STREAMS.md)
- [Model contracts](docs/V1_MODEL_CONTRACTS.md)
- [Historical README](docs/historical/README_pre_scientific_release.md)

The historical README and scale-study notebook are
preserved for provenance. Their older instructions
should not be treated as the current V1 protocol.

## Licensing

See the repository LICENSE and the retained upstream
VECTOR-CARS license notice in `licenses/VECTOR-CARS.txt`.

Classical prCARS implementations remain external
dependencies rather than redistributed source.
