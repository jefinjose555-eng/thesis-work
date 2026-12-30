# Changelog

## v1.1 (December 2026) - sampler correction
- Fixed: `random.triangular(low, high, mode)` was called as (optimistic, most likely, pessimistic). It is now called as (optimistic, pessimistic, most likely) in `adaptive_pipeline.py` and `monte_carlo_pipeline.py`. The `safe_triangular` wrapper was removed from the TAWOS scripts.
- All experiments of Chapter 5 were rerun. P85 values are higher than in v1.0 (prototype 119.22 h instead of 110.03 h; TAWOS subgraph about 3,234 h instead of about 2,620 h).
- New selection policies: `cr` (highest risk score among tasks on the current critical path), `crx` (risk x most likely duration on the critical path).
- New exploratory script `dep_relax.py`: relaxes (removes) dependencies instead of crashing tasks; results in `results/dep.json` (thesis Section 5.13).
- All runs are seeded. See `results/` for the output JSON files.

## Reproduce
    python run_prototype.py
    python seeded_experiments.py synthetic 1 10 syn.json
    POLICIES=ml,risk,cp,cr,crx python seeded_experiments.py tawos 1 10 tawos.json
    TAWOS_DIR=tawos_extracted python empirical_experiments.py
    python dep_relax.py 1 10 dep.json
