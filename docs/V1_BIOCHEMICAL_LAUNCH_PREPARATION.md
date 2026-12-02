# Isolated biochemical launch preparation

The preparation interface is `python -m CARSBench.ml.v1_biochemical_launcher`.
Use `--help` to see required arguments. It verifies historical source checksums,
creates a fresh output directory outside the frozen project, stages architecture
sources and links only H train and validation batch folders. Output writes are
redirected to the new directory via a local symbolic link. The original source
bytes are retained. For VECTOR and KK only explicitly named top-level settings
are transformed. All other AST nodes are preserved.

This is a preparation interface, not a fully validated training launcher. The
prepared command is recorded but not executed. Input links are read-only by
reviewed program convention, not OS permissions. Dataset hashes are not fully
verified by this interface. Before running full training, verify the historical
input manifests, run isolated optimization and checkpoint smoke tests, and
check output routing. GPU availability and the full training execution are
not established by preparation. Temporary working directories must be restaged
after a runtime restart. Do not execute a prepared command until those checks
are complete. No historical checkpoints are resumed by this preparation.
