# Frozen V1 acquisition scoring

A, B, C, D, E, F, G and J use the A training target standard deviation.
The normalized MSE is mean(((prediction - target) / target_std)**2).
Pearson is undefined when the centered norm product is at most 1e-12.
Peak prominence is 0.15 times the reference P95-P5 range; minimum separation
is 10 cm^-1 and the greedy matching tolerance is 8 cm^-1.
Seed-level F1 is micro-aggregated from summed counts.
Domain F retains full-axis scoring for historical comparability; regional
retrieval and completion are separate future analyses.

The scoring equations were recovered from acquisition notebook cells 22, 25,
28, 31, 34, 37, 40 and 43. The replay compares frozen predictions to the
historical samplewise scores and seed summaries. Fixed-subset checkpoint
replay is separate from full-dataset inference reproduction.
