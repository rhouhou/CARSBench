# Historical retrieval implementations

## VECTOR-8

Integration available: True

The historical model uses CAE_4 with 1024 input points,
kernel size 8, additive skip connections and an identity
output activation.

Expected parameter count: 2,756,352.

Upstream repository: https://github.com/villawang/VECTOR-CARS.git

Matching historical revision: 420c1a0ff38076d04d74a43d6c9fc63021a8a10a

Historical source SHA-256:

`8973093a87b17e26a084b5e48e5dfbcd05f52e14a11ddc657be48456cbbc41fa`

When integrated, the upstream MIT license notice is
retained in `licenses/VECTOR-CARS.txt`.

Reference publication:

Wang et al., VECTOR: Very deep convolutional
autoencoders for non-resonant background removal
in broadband coherent anti-Stokes Raman scattering.

DOI: 10.1002/jrs.6335

## Classical KK and maximum entropy

The historical prCARS repository is an explicit
external dependency, not vendored source.

Repository: https://github.com/rhouhou/prCARS.git

Pinned revision: `1c2a7cee8d2f445a5de3fc55e48c08050e114b52`

To obtain the historical implementations:

```bash
git clone https://github.com/rhouhou/prCARS.git
git -C prCARS checkout 1c2a7cee8d2f445a5de3fc55e48c08050e114b52
```

The CARSBench classical interface verifies the exact
historical method-source checksums before loading.

The KK and MEM diagnostic configurations are not
automatically equivalent to independent validated
benchmark methods.

The historical MEM configuration using KK phase
must be distinguished from direct MEM phase retrieval.

## Validation scope

Source verification, architecture equivalence and
source-validation diagnostics do not constitute a
complete historical trained-checkpoint replay.

External implementations are used only when their
required source identities can be verified.

## Observed MEM diagnostic limitation

On three frozen H source-validation spectra:

- MEM orders 8 and 16 with KK phase produced identical
  imaginary susceptibility outputs.
- These outputs differed from classical KK.
- Direct MEM phase produced effectively zero imaginary
  susceptibility, with maximum absolute amplitudes
  below 1e-14.

These observations do not establish mathematical
equivalence or failure for all possible spectra.

MEM is retained for historical diagnostic reproduction,
not presented as a validated independent benchmark
baseline.
