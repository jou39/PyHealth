Step-wise embeddings and test-time missingness (synthetic data)
===============================================================

Paper: Kuznetsova et al., On the Importance of Step-wise Embeddings for
Heterogeneous Clinical Time-Series, ML4H 2023.
https://proceedings.mlr.press/v225/kuznetsova23a.html

Script: physionet2012_mortality_stepwise_transformer.py

Setup
-----

Synthetic stays shaped like the output of PhysioNet2012InHospitalMortality:
48 hourly steps, 36 variables, an observed mask and 8 static features. Three
embeddings share one temporal Transformer: raw, direct FTT and grouped FTT.
Each is trained with 3 seeds (8 epochs, model selection on validation AUPRC)
and then evaluated without retraining after masking an extra 0, 10, 30 and
50 percent of the observed test values. Masks are fixed per level and
identical across models and seeds. The test set has 120 synthetic stays.

Results (mean and standard deviation over 3 seeds)
--------------------------------------------------

| model   | mask | AUPRC         | AUROC         |
|---------|------|---------------|---------------|
| raw     | 0.0  | 0.574 +- 0.023 | 0.798 +- 0.037 |
| raw     | 0.1  | 0.516 +- 0.006 | 0.771 +- 0.042 |
| raw     | 0.3  | 0.530 +- 0.039 | 0.775 +- 0.028 |
| raw     | 0.5  | 0.476 +- 0.076 | 0.739 +- 0.058 |
| direct  | 0.0  | 0.510 +- 0.029 | 0.824 +- 0.012 |
| direct  | 0.1  | 0.483 +- 0.015 | 0.811 +- 0.004 |
| direct  | 0.3  | 0.517 +- 0.017 | 0.803 +- 0.014 |
| direct  | 0.5  | 0.484 +- 0.067 | 0.783 +- 0.030 |
| grouped | 0.0  | 0.505 +- 0.049 | 0.778 +- 0.038 |
| grouped | 0.1  | 0.466 +- 0.033 | 0.767 +- 0.042 |
| grouped | 0.3  | 0.492 +- 0.047 | 0.762 +- 0.037 |
| grouped | 0.5  | 0.448 +- 0.024 | 0.737 +- 0.037 |

Parameters: raw 8,689, direct 12,001, grouped 35,585.
Mean training time: raw 1.5 s, direct 19.1 s, grouped 16.6 s.

Findings
--------

Differences between the embeddings are within seed variance on this small
synthetic set, so no ranking is claimed. AUROC decreases with masking for all
three models. AUPRC is not monotone in the mask level because the test set is
small. The script shows that the pipeline runs end to end; the claims of the
paper are evaluated on PhysioNet 2012 Set A separately.