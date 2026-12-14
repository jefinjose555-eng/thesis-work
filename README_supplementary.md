# Supplementary experiments (thesis Section 5.10, Appendix 13)

Run from the repository root, next to adaptive_pipeline.py and synthetic_generator.py.
These scripts do not modify the original pipeline.

    pip install -r requirements.txt -r requirements_supplementary.txt

TAWOS files are read from `tawos_extracted/` (override with the TAWOS_DIR environment variable):
`dag_pert_ready/tasks_pert.csv`, `dag_pert_ready/edges_dag.csv`, `tawos_tasks_and_links.csv`.

    python seeded_experiments.py tawos thesis 1 10 results_tawos_thesis.json
    python seeded_experiments.py tawos corrected 1 10 results_tawos_corrected.json
    python seeded_experiments.py synthetic thesis 1 10 results_syn_thesis.json
    python seeded_experiments.py synthetic corrected 1 10 results_syn_corrected.json
    python risk_models.py            # writes risk_models.json

"thesis" = sampling as in the published runs; "corrected" = triangular(O, P, mode=M).
The TAWOS runs take roughly 1-2 minutes per seed. Results are exploratory, not part of version 1.0-adaptive.
