# Rejected Experiment: Manual Query Decomposition Tuning

> **Methodological Note:** This experiment was rejected due to target-corpus leakage and is excluded from all reported metrics. `benchmark/tasks.json` was restored to the pre-error-analysis baseline prior to final evaluation.

During error analysis on 5 failed queries (`bomber`, `kotleti`, `plombir`, `rubashka`, `taco`), manually tailoring modality sub-queries toward target video transcripts and frame captions introduced ground-truth leakage into the evaluation inputs. All query decompositions in `benchmark/tasks.json` were reverted to unbiased formulations.
