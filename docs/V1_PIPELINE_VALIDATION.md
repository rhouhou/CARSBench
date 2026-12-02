# Historical V1 pipeline validation (R3)

This is a software-reproducibility milestone, not a new scientific benchmark
release. The frozen benchmark, trained checkpoints and historical scores are
unchanged. The package version remains 0.2.0; this is a development update to main.

## Validation performed

- Six acquisition and six biochemical training contracts: identical initialized
  predictions and objective values on two source-training spectra per comparison.
- 36 historical checkpoints: 216 fixed-subset inference comparisons (32 spectra
  each), all within an absolute tolerance of 1e-5. This includes 18 H-validation
  comparisons; the other 198 comparisons are on historical test domains.
- Full frozen scoring replay: 144 acquisition and 54 biochemical model/seed/domain
  evaluations, covering 1,980,000 spectrum-level records. IDs and discrete peak
  counts matched exactly; continuous metrics matched to floating-point precision.
  These records reuse test spectra across models and training seeds and are not
  independent observations. This is scoring of stored predictions, not full
  end-to-end inference replay.
- Six biochemical training configurations: two-epoch continuous and interrupted
  CPU runs on artificial fixtures. Final model, optimizer and RNG states and
  best checkpoint agreed exactly for each configuration. No historical training
  data or test data was used for smoke training. The smoke harness used explicit
  reduced-data, CPU and epoch-limit adaptations of the archived trainers.
- R3g repository checks: 275 tests, Black, Ruff and the 11-domain simulator smoke
  test passed. The R3h training tests were separate from this regression suite.

## Unresolved limitations

Both H dataset manifests matched the existing registry, but the registry lacks
an independently verified historical anchor. All 110 H train/validation batch
hashes were recorded; one validation batch matched six historical diagnostic
records whose manifests are themselves unanchored. The other 109 batch hashes
lack historical expected values. No checksum mismatch was observed, but complete
historical byte-level identity has not been established. Current hashes are a
prospective inventory, not retroactive proof of original data identity.

The full historical GPU training trajectory has not been reproduced. The H
launcher prepares commands only; it does not enforce OS-level read-only inputs
or complete historical batch-hash verification. Do not execute full jobs on the
frozen dataset links. Use a separate verified copy and validate output routing.
The original recovery archive and frozen datasets/checkpoints are external
reproduction dependencies; a clean-install end-to-end research run is pending.

The historical seed-collision issue, K conditional-secondary classification,
MEM correction, physical and biochemical validation, equal-information controls,
paired factorial acquisition study and target-domain-trained reference controls
remain open scientific work. See [the roadmap](SCIENTIFIC_VALIDATION_ROADMAP.md).
