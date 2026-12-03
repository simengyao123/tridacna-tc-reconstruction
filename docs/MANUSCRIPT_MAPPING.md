# Manuscript to workflow mapping

Checked against the December 2026 Earth and Space Science submission manuscript. Run stages with `python run.py STAGE` from the project root. Generated paths below are relative to the run directory (default `results/default`). The wildcard in specimen outputs stands for `xb10` or `lhj2`. Run `prepare` first or use the README's `reproduce` command.

| Figure | Script or source | Output or scope |
| --- | --- | --- |
| Fig. 1. Study framework | Author-prepared schematic, Section 2.1 | No plotting stage. |
| Fig. 2. BiLSTM-Attention architecture | Author-prepared schematic, Section 2.4.1 | Architecture implemented in `scripts/model_core.py`. |
| Fig. 3. Validation confusion matrices | `evaluate`, scripts/evaluate_models.py | Cross-tabulate `true_label` and `predicted_label` in `evaluate/*_daily_probability.csv` for the supplied checkpoints. The training script writes `train/*_confusion_matrix.png` for newly trained models. |
| Fig. 4. Daily validation TC probabilities | `evaluate`, scripts/evaluate_models.py | The same CSV gives dates, TC probabilities and reference days for each panel (threshold 0.5). Retraining writes `train/*_daily_tc_probability.png`. |
| Fig. 5. Modern growth and TDI features by label | `features`, scripts/plot_features.py | `features/basic_features.png` (I) and `features/tdi_features.png` (II). |
| Fig. 6. TC-specific SHAP | `shap --sample XB10` and `shap --sample LHJ2`, scripts/explain_shap.py | Panels a,b use `shap/*_tc_temporal_contribution.png`; c,d use `shap/*_tc_feature_time_heatmap.png`. Archived panel data are in the repository's `reference_results/shap_tc_temporal_*` directories. |
| Fig. 7. Feature densities for XB10, LHJ2 and A114 | `domains`, scripts/compare_domains.py | `domains/three_sample_feature_kde.png` and the Section 3.4 distances in `domains/source_domain_compatibility.xlsx`. |
| Fig. 8. A114 seasonal proportions | `predict` then `events`, scripts/predict_fossil.py and scripts/extract_events.py | `events/a114_seasonal_event_summary.xlsx` and `events/a114_seasonal_event_proportion.png`. |
| Fig. 9. A114 monthly frequencies | Same stages as Fig. 8 | `events/a114_monthly_event_counts.xlsx` and `events/a114_monthly_event_comparison.png`. |

Section 2.3.1 uses `prepare` to calculate the daily TDI descriptors. For Sections 2.5.2 and 3.5, the intermediate files are `predict/a114_daily_probability.xlsx`, `events/a114_predicted_event_list.xlsx` and `events/a114_reference_event_list.xlsx`.

| Table | Stage and inputs | Coverage |
| --- | --- | --- |
| Table 1. Specimens and records | `prepare`, scripts/prepare_data.py | `prepare/data_audit.json` gives row and label counts. The modern class counts use the analysis subset. A114 markers denote manual anomalies. Specimen identity, site and chronology come from the source studies in the [data dictionary](DATA_DICTIONARY.md#specimen-sources-and-data-terms). |
| Table 2. Modern classification by class | `evaluate` with supplied checkpoints | `evaluate/*_classification_report.csv` gives class metrics, support and overall accuracy. |
| Table 3. Four-model comparison | Run `python scripts/paper_baselines.py` for the six recurrent-model rows. Use the `rf` stage once per specimen for Random Forest. | The script checks daily predictions against the archived reports and writes `validation_four_metrics.csv`. Add `--retrain` to refit LSTM and mean-pooled BiLSTM. BiLSTM-Attention uses the Table 2 reports. Random Forest metrics are in `rf/*_random_forest_metrics.csv`. |
| Table 4. Two versus six input features | `train` for each specimen with `configs/basic_features.json` or `configs/paper.json` | The six-feature rows are also available from Table 2. Refit the two-feature models and read `train/*_classification_report.csv` in each experiment directory. |
| Table 5. Temporal windows | `train` for each specimen with `configs/window_3_3.json`, `configs/paper.json` (5+3), or `configs/window_3_5.json` | Table 2 covers the default 5+3 rows. The 3+3 and 3+5 rows require retraining. Use a separate run directory per configuration. |

The [verification record](VERIFICATION.md) identifies which stages have been executed and which comparisons still require original experiment artifacts or retraining.
