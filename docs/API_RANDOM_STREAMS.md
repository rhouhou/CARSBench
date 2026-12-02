# Public API random-stream policy

The previous API could reuse identical Raman targets
across independently requested acquisition domains when
the same random seed was supplied.

The default public API now derives separate deterministic
128-bit configuration and simulation seeds from the
master seed, domain, split, sample index and stream name.

## Independent generation

```python
import CARSBench as cb

train = cb.generate_dataset(
    100, "A_typical", 42, split="train"
)

test = cb.generate_dataset(
    100, "B_high_res", 42, split="test"
)

test_next = cb.generate_dataset(
    100, "B_high_res", 42,
    split="test", start_index=100
)
```

Identical arguments reproduce identical samples.
Different split names or nonoverlapping sample indices
must be used when constructing separate datasets.

Independent random streams are not a mathematical
guarantee that two generated molecular spectra can never
coincide. A 128-bit hash also does not guarantee absolute
seed uniqueness.

## Legacy generation

```python
batch = cb.generate_dataset(
    100, "A_typical", 42, sampling_mode="legacy"
)
```

Legacy mode preserves the previous public API semantics.
Do not use it to create independent training and test
sets across domains.

Legacy mode is not a validated paired-counterfactual
generation interface.

## Frozen V1 benchmark

The historical official generation script, domain
specifications, dataset manifests and numerical results
are unchanged.

The official V1 generation procedure has separately
documented 32-bit simulation-seed collisions. Correcting
the public API does not retroactively resolve them.

Independent generation changes the numerical output
of existing public API calls unless legacy mode is
explicitly selected.

Historical seed reproduction and the new independent API
must therefore be distinguished in research records.
