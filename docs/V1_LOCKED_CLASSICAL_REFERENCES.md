# Locked classical references (R5c)

This additive interface does not alter the historical V1 methods or results.

- Historical prCARS: `1c2a7cee8d2f445a5de3fc55e48c08050e114b52`.
- Corrected prCARS: `f2abc60d118f8e0a36a2432be285ee5f9f13a4a4`.
- R5c configuration SHA-256: `b73651a860cc0492f4d78849a721f103bf5d07027a45de0bd3e2fd1793e17d9e`.

```python
from CARSBench.benchmark.v1_classical_references import ClassicalReferences

ref = ClassicalReferences("/path/to/prcars-at-corrected-commit")
raman, clipped_bins = ref.predict(axis, measured_intensity, observation_mask,
                                  track="A", method="MEM", calibrated=True)
```

The full-window wrapper estimates a degree-two Chebyshev envelope from log
measured intensity, applies the locked positive floor, reconstructs the
uniform axis, and uses complex-moment MEM order 128 or sign-corrected pinned KK
with Gaussian smoothing (sigma 4 bins). Neither method uses boundary extension.
The track-specific affine coefficients were selected on source validation,
not on target data. `calibrated=False` omits this final affine transformation,
but retains the envelope estimation and locked smoothing; it is not an
absolute susceptibility or known-reference retrieval. The calibrated offset
produces a nonzero constant for pure NRB. Do not equate the two outputs.

The locked settings optimize RMSE, not peak F1. MEM exhibited a substantial
false-positive peak burden in source confirmation and isolated noise tests.
These are new classical references, not replacements for frozen results.
Partial windows (including Domain F), complex intrinsic NRB, full PEC/SEC and
measured-data validation are outside this interface's validated scope.
