# Scientific validation roadmap

Frozen V1 remains unchanged. New experiments use separately versioned outputs,
explicit protocols, independent dataset streams and documented provenance.
Manuscript preparation is deferred until the scientific release is validated.

## Required work packages

1. Finish portable training and inference workflows, smoke-test isolated training,
   publish cumulative software changes and verify remote CI. Replay all historical
   predictions if full end-to-end equivalence is required; fixed subsets do not
   establish full-dataset prediction parity. Repair missing notebook dependencies.
2. Recover existing NRB, chemistry, external-generator and window diagnostics.
3. Correct and validate MEM against published mathematics and analytical targets;
   select settings using source validation only, then freeze the method. Compare
   with classical KK under matched reference information. Preserve historical MEM.
4. Quantify historical 32-bit seed collision effects on targets and metrics,
   including training/validation overlap and K conditional reporting. Use independent
   128-bit streams for new datasets. Verify the H validation provenance chain.
5. Stress-test NRB reference mismatch separately from complex or varying intrinsic
   NRB. Validate the four active V1 biochemical prototypes, not only the V2 library.
6. Strengthen chemistry OOD with paired chemistry/acquisition counterfactuals.
   Distinguish shared peaks from truly novel spectral information. Report shape and
   scale metrics for external generators; label amplitude-oracle results explicitly.
7. Investigate partial observation with observed and unobserved metrics, matched
   observation masks and equal-information neural/classical comparisons. Preserve
   the historical F-window positional null result.
8. Paired factorial acquisition extension: resolution (typical/high/low), noise
   (typical/high), calibration (typical/shifted), window (full/partial), response
   (typical/shifted), for 3 x 2^4 = 48 candidate conditions. Include combinations of
   two through five shifted factors, and J-like conditions. Pair the same latent
   Raman susceptibility across conditions, use distinct held-out latent IDs and
   explicit nuisance/random-stream policies. Keep acquisition operator order
   physically consistent. Factor ranges, feasibility, sample size, estimands,
   interactions and multiplicity treatment must be fixed before test generation.
   Evaluate frozen A-trained models without tuning on these tests. Use paired
   uncertainty and interaction contrasts; treat partial-window completion separately.
9. Target-domain-trained reference controls: train and validate matched models on
   independent target-distribution splits and evaluate on exactly the same held-out
   target test spectra as A-trained models (H-trained for biochemical controls).
   Compare matched architectures, training budgets, input information, target
   scale and seeds; prioritize F and representative single/compound shifts, then
   expand as justified. A target-trained reference is not an absolute oracle or
   a guaranteed upper bound. Quantify the generalization gap separately from
   residual target-domain reconstruction error. Predefine selection and budgets.
10. Complete internal paired bootstrap comparisons and independent dataset-seed
    replications. Resample latent spectrum IDs jointly across methods and conditions;
    preserve model-seed dependence and recompute micro-F1 from counts. Report
    conditional uncertainty separately from training and dataset variation.
11. Publish final numerical evidence, reproducibility instructions, corrected
    results and explicitly versioned extensions. Complete independent clean-install
    reproduction before final research release and manuscript preparation.

## Status of extension design

The factorial and target-trained controls are required research work, not completed
experiments. The 48-condition count is a proposed design, not an approved sample
size. No new data, training, or OOD evaluations are authorized by this roadmap.
