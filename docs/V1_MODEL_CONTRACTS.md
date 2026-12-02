# Frozen V1 model and preprocessing contracts

The final V1 benchmark used 1024-point spectra and
training-source normalization statistics.

## Model identification

The reported CNN is `CARSBenchCNN1D` in
`CARSBench.ml.cnn1d`, the residual dilated architecture
with 23,497 trainable parameters.

The earlier generic CNN baseline is not interchangeable
with this architecture.

## Input and target conventions

| Model | Input | Target units |
|---|---|---|
| CNN | Standardized (B, 1, 1024) | Scaled |
| BiLSTM | Standardized (B, 1, 1024) | Scaled |
| U-Net | Standardized (B, 1, 1024) | Scaled |
| VECTOR-8 | Standardized (B, 1024) | Scaled |
| KK-supervised | Raw spectrum and mask (B, 1024) | Original |
| KK-physics | Raw spectrum and mask (B, 1024) | Original |

Conventional inputs are standardized using the source
training input mean and standard deviation.

Conventional targets are divided by the source training
target standard deviation, without mean subtraction.

KK models perform their own internal normalization.
They must not receive already standardized inputs.

The conventional models do not explicitly receive the
observation mask. This is a limitation of the historical
comparison, particularly for Domain F.

## Frozen normalization

| Statistic | A acquisition | H biochemistry |
|---|---:|---:|
| Input mean | 1.000867663625782 | 1.0061562899788334 |
| Input SD | 0.14898341368923718 | 0.1560744426471149 |
| Target SD | 0.045106746202851766 | 0.04925907297029841 |

## Compatibility

The frozen V1 preprocessing module preserves the
historical transformations without modifying the
legacy public preprocessing API.

A 1024-point input restriction is intentional for
historical reproduction. Variable-length reconstruction
requires a separately validated implementation.

VECTOR-8 preprocessing is covered, but executable
VECTOR-8 model integration remains pending.

Mask-aware conventional architectures, equal-information
comparisons and in-domain partial-window controls are
future validation experiments, not completed V1 results.

The new preprocessing module must be connected to the
restored experiment runners before the full scientific
pipeline can be considered reproducible.
