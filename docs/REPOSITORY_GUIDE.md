# CARSBench Repository Guide

## Library structure

| Module | Responsibility |
|---|---|
| configs | Configuration loading and resolution |
| physics | Raman susceptibility and CARS forward modelling |
| instrument | Spectral axis, detector, noise and instrument response |
| domains | Domain definitions and parameter sampling |
| datasets | Dataset generation, schema and storage |
| ml | Neural network models and training utilities |
| benchmark | Evaluation protocols, metrics and baselines |
| spatial | Spatial and hyperspectral simulation |
| tasks | Retrieval targets and transformations |
| io | Functional input/output interfaces |
| viz | Visualization |
| utils | Shared utilities |

## Scientific compatibility

The historical benchmark implementations and specifications
are retained to support scientific reproducibility.

The nested dictionary merge implementation is centralized
in `CARSBench.utils.mappings`. Existing import paths
remain supported.

## Research script index

The following categories are provisional classifications
based on filenames and detected workflow references.
They are not evidence that a script is obsolete.

Scripts retain their existing paths. Some require
specific datasets, checkpoints or experimental settings.

Do not run every script indiscriminately.

| Script | Proposed purpose | Reference status |
|---|---|---|
| [08_run_acquisition_scale_study.py](../scripts/08_run_acquisition_scale_study.py) | Benchmark experiments | private_research_referenced |
| [12_run_baseline_benchmark.py](../scripts/12_run_baseline_benchmark.py) | Benchmark experiments | publicly_referenced |
| [14_summarize_baseline_results.py](../scripts/14_summarize_baseline_results.py) | Benchmark experiments | private_research_referenced |
| [04_run_chemistry_baseline_smoke.py](../scripts/04_run_chemistry_baseline_smoke.py) | Biochemical validation | standalone_or_unreferenced |
| [05_diagnose_chemistry_shift.py](../scripts/05_diagnose_chemistry_shift.py) | Biochemical validation | standalone_or_unreferenced |
| [06_diagnose_glycogen_bands.py](../scripts/06_diagnose_glycogen_bands.py) | Biochemical validation | standalone_or_unreferenced |
| [07_heldout_component_recovery.py](../scripts/07_heldout_component_recovery.py) | Biochemical validation | standalone_or_unreferenced |
| [07_validate_chemistry_HI.py](../scripts/07_validate_chemistry_HI.py) | Biochemical validation | standalone_or_unreferenced |
| [23_inventory_raman_reference.py](../scripts/23_inventory_raman_reference.py) | Biochemical validation | private_research_referenced |
| [24_validate_raman_prototypes.py](../scripts/24_validate_raman_prototypes.py) | Biochemical validation | private_research_referenced |
| [25_validate_major_raman_peaks.py](../scripts/25_validate_major_raman_peaks.py) | Biochemical validation | private_research_referenced |
| [26_build_raman_consensus_catalog.py](../scripts/26_build_raman_consensus_catalog.py) | Biochemical validation | private_research_referenced |
| [29_fit_raman_linewidths_v2.py](../scripts/29_fit_raman_linewidths_v2.py) | Biochemical validation | private_research_referenced |
| [check_biochemical_peaks.py](../scripts/check_biochemical_peaks.py) | Biochemical validation | standalone_or_unreferenced |
| [check_chemistry_hi.py](../scripts/check_chemistry_hi.py) | Biochemical validation | standalone_or_unreferenced |
| [01_generate_all_seeds.py](../scripts/01_generate_all_seeds.py) | Dataset generation | publicly_referenced |
| [01_generate_full_dataset.py](../scripts/01_generate_full_dataset.py) | Dataset generation | private_research_referenced |
| [02_generate_v1_splits.py](../scripts/02_generate_v1_splits.py) | Dataset generation | private_research_referenced |
| [02_qa_simulation.py](../scripts/02_qa_simulation.py) | Dataset quality control | standalone_or_unreferenced |
| [08_general_domain_qc.py](../scripts/08_general_domain_qc.py) | Dataset quality control | publicly_referenced |
| [09_specific_domain_qc.py](../scripts/09_specific_domain_qc.py) | Dataset quality control | publicly_referenced |
| [check_compound_jk.py](../scripts/check_compound_jk.py) | Dataset quality control | standalone_or_unreferenced |
| [check_generation_invariance.py](../scripts/check_generation_invariance.py) | Dataset quality control | standalone_or_unreferenced |
| [check_per_sample_variation.py](../scripts/check_per_sample_variation.py) | Dataset quality control | standalone_or_unreferenced |
| [00_smoke_test.py](../scripts/00_smoke_test.py) | Development and smoke checks | publicly_referenced |
| [03_run_baseline_smoke.py](../scripts/03_run_baseline_smoke.py) | Development and smoke checks | standalone_or_unreferenced |
| [check_generated_smoke.py](../scripts/check_generated_smoke.py) | Development and smoke checks | standalone_or_unreferenced |
| [15_generate_crimson_cross_simulator.py](../scripts/15_generate_crimson_cross_simulator.py) | External simulator validation | private_research_referenced |
| [16_prepare_crimson_fingerprint_adapter.py](../scripts/16_prepare_crimson_fingerprint_adapter.py) | External simulator validation | private_research_referenced |
| [17_train_fingerprint_source_models.py](../scripts/17_train_fingerprint_source_models.py) | External simulator validation | private_research_referenced |
| [18_evaluate_crimson_cross_simulator.py](../scripts/18_evaluate_crimson_cross_simulator.py) | External simulator validation | private_research_referenced |
| [19_diagnose_cross_simulator_scale_mismatch.py](../scripts/19_diagnose_cross_simulator_scale_mismatch.py) | External simulator validation | private_research_referenced |
| [20_prepare_crimson_seed_adapter.py](../scripts/20_prepare_crimson_seed_adapter.py) | External simulator validation | private_research_referenced |
| [21_evaluate_crimson_external_seeds.py](../scripts/21_evaluate_crimson_external_seeds.py) | External simulator validation | private_research_referenced |
| [22_make_cross_simulator_figures.py](../scripts/22_make_cross_simulator_figures.py) | External simulator validation | private_research_referenced |
| [06_validate_spectra.py](../scripts/06_validate_spectra.py) | Manual classification required | publicly_referenced |
| [check_calibration.py](../scripts/check_calibration.py) | Physics and instrument validation | standalone_or_unreferenced |
| [check_domain_calibration.py](../scripts/check_domain_calibration.py) | Physics and instrument validation | standalone_or_unreferenced |
| [check_photon_counts.py](../scripts/check_photon_counts.py) | Physics and instrument validation | standalone_or_unreferenced |
| [check_rnr_ratio.py](../scripts/check_rnr_ratio.py) | Physics and instrument validation | standalone_or_unreferenced |
| [check_rnr_stability.py](../scripts/check_rnr_stability.py) | Physics and instrument validation | standalone_or_unreferenced |
| [check_step1_physics.py](../scripts/check_step1_physics.py) | Physics and instrument validation | standalone_or_unreferenced |
| [03_paper_figures.py](../scripts/03_paper_figures.py) | Visualization | standalone_or_unreferenced |
| [04_boxplot.py](../scripts/04_boxplot.py) | Visualization | standalone_or_unreferenced |
| [05_categorical_bar.py](../scripts/05_categorical_bar.py) | Visualization | standalone_or_unreferenced |
| [11_make_readme_figures.py](../scripts/11_make_readme_figures.py) | Visualization | standalone_or_unreferenced |

## Testing limitations

The current regression suite exercises the main simulator,
benchmark and machine learning functionality.

The io, spatial and tasks subpackages require dedicated
test coverage improvements.

Absence of test coverage does not establish that a module
is unused or safe to remove.

## Research release status

The complete frozen scientific evidence, training runners
and historical analysis implementations are preserved
separately pending the scientific release.
