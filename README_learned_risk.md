# Learned risk scores in the closed loop (thesis Section 5.10.5)

Run from the folder that holds adaptive_pipeline.py, synthetic_generator.py and the other scripts.
Set TAWOS_DIR to the tawos_extracted folder (PowerShell: `$env:TAWOS_DIR="C:\path\to\tawos_extracted"`).

1. Train XGBoost, simplified ANFIS and a compact KAN-style net, write the risk table:
   `py learned_risk.py`   -> learned_risk.csv, learned_risk_cv.json
2. Sweep the optimizer with one learned score (10 seeds, 2/10/25/40 crashes):
   `$env:RISK_FILE="learned_risk.csv"; $env:RISK_COL="risk_hybrid"; py seeded_experiments.py tawos thesis 1 10 lr_risk_hybrid.json`
   (use risk_xgb, risk_anfis, risk_kan for the other scores)
3. Critical-path control: `$env:POLICIES="cp"; Remove-Item Env:RISK_FILE; py seeded_experiments.py tawos thesis 1 10 cp_thesis.json`
4. Random-ranking control: `random_risk.csv` has 30 random rankings (columns r0..r29); run step 2 with each of r0..r29 as RISK_COL.

Needs: numpy, scikit-learn, xgboost (see requirements_supplementary.txt). The KAN-style net is a compact NumPy
implementation, not the B-spline KAN of Liu et al. (2024). Seeds vary simulation noise only; task selection is deterministic.