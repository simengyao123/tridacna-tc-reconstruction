# Verification record

## Original verification

Validation completed on 8 October 2026 using the recorded local Python environment.

| Check | Observed result |
| --- | --- |
| Features regenerated from supplied daily files | All dates and labels matched reference files; maximum feature difference below 6e-15 |
| XB10 checkpoint on 177 held-out days | TC F1 0.8243243243; all labels matched archive; largest probability difference 1.20e-7 |
| LHJ2 checkpoint on 330 held-out days | TC F1 0.5882352941; all labels matched archive; largest probability difference 1.79e-7 |
| Fossil event reconstruction | 60 candidates, 81 final model events, 96 manual reference events |
| June–November model / reference proportions | 50/81 = 61.7%; 58/96 = 60.4% |
| Monthly correlations | June–November r=0.802, p=0.055; all months r=0.652, p=0.022 (rounded) |
| Source comparison | LHJ2 Wasserstein 0.286028 and MMD squared 0.063717; XB10 1.211292 and 0.603150 |
| Random Forest, XB10 / LHJ2 TC F1 | 0.6611570248 / 0.2, matching Table 3 after rounding |
| Full SHAP and 1,000 episode bootstraps | Recomputed for both samples; all numeric temporal-summary fields matched supplied summaries |
| SHAP post/pre mean contribution ratio, XB10 | 1.5788536314, 95% interval 1.1652087144–1.9969387480 |
| SHAP post/pre mean contribution ratio, LHJ2 | 2.8764871309, 95% interval 2.1625767475–3.8003091913 |
| Training entry point | One-epoch LHJ2 smoke run completed and saved weights, scaler, history, reports and figures in a separate scratch run |
| Boundary regression tests | Three tests passed: seasonal sequence gaps, TDI alignment/padding, event filtering/merging/splitting |
| Python syntax and comment audit | All Python files parsed; no Chinese comments or docstrings remained |

The workflow creates regenerated outputs and timestamped logs under `results/default`; these generated files are excluded from this distribution. Two initial Random Forest attempts failed because Windows denied creation of a multiprocessing pipe; reruns passed after defaulting to one worker. Their logs are retained in the local preparation backup, outside this distribution. A training smoke run is not a replication of the full optimization experiment. Full retraining and the Table 4–5 ablation grid were not rerun, and cross-platform clean installation was not tested.

These checks establish computational agreement with supplied artifacts, not independent scientific validation. In particular, the checkpoint selection/evaluation issue and upstream data provenance remain as documented in `SCIENTIFIC_NOTES.md`.

## December 2026 submission check

On 3 December 2026, `python run.py reproduce` completed in a separate run directory in the existing Windows Python 3.11.15 environment. All six stages completed. The modern predicted labels matched the archive on all 177 XB10 and 330 LHJ2 validation days. The largest absolute probability differences were approximately 1.19e-7 and 1.79e-7, respectively. XB10 accuracy and TC F1 were 0.853107 and 0.824324. LHJ2 accuracy and TC F1 were 0.893939 and 0.588235.

Splitting 60 initial A114 segments yielded 81 candidate events, including 50 in June through November, compared with 58 of the 96 manual reference events. LHJ2–A114 mean standardized Wasserstein distance was 0.286028 and MMD squared was 0.063717. All three boundary regression tests passed. This run used the supplied checkpoints. Random Forest, SHAP, full model training, the Table 4–5 ablation grid and clean-environment installation were outside this run.

## Table 3 supplementary verification on 3 December 2026

The archive under `reference_results/paper_baselines` comes from the 18 November 2026 supplementary experiment. Its two input feature workbooks match the bundled reference-feature workbooks byte for byte. The supplementary script trains the mean-pooled LSTM and BiLSTM and reads the BiLSTM-Attention reports from the main experiment.

Both the archive check and a fresh CUDA training run completed. For each baseline, the validation dates, labels, predicted classes and saved TC probabilities matched the archived daily CSVs on all 177 XB10 days and 330 LHJ2 days. The separate Random Forest stage was also rerun for both specimens. All 32 reported values (accuracy, TC precision, TC recall and TC F1 across eight rows) matched manuscript Table 3 at its displayed precision.
