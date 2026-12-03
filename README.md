# Tridacna tropical cyclone disturbance reconstruction

Code and data accompanying **An explainable deep-learning framework for extracting potential tropical cyclone-related disturbance signals from modern and fossil Tridacna growth records**.

This project calculates four local TC Disturbance Index (TDI) descriptors, evaluates modern-specimen BiLSTM-Attention classifiers, compares modern and fossil feature distributions, explains TC-class predictions, and reconstructs potential disturbance events in fossil specimen A114.

The supplied trained models reproduce the manuscript's modern classification results and its 81-event A114 reconstruction. See [scientific and implementation notes](docs/SCIENTIFIC_NOTES.md).

Repository: [simengyao123/tridacna-tc-reconstruction](https://github.com/simengyao123/tridacna-tc-reconstruction).

## Installation

Use Python 3.11 in a dedicated environment. Validation used Python 3.11.15 on Windows with the versions in `requirements.txt`. The PyTorch build used during validation was 2.6.0+cu124. A CPU installation is sufficient for inference; training and SHAP can use a compatible GPU automatically.

```console
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`. Run all commands below from this project's directory. A clean installation on another operating system has not been tested. Installation needs internet access; the supplied-data workflow itself does not download anything.

## Reproduce the main results with supplied checkpoints

```console
python run.py reproduce
```

This runs data preparation, modern-checkpoint verification, A114 inference, event extraction, domain comparison and feature plots. It uses `models/reference` and writes to `results/default`. It does not train a replacement model. Expected results:

| Result | Expected value |
| --- | --- |
| XB10 records; validation records | 587; 177 |
| LHJ2 June–November records; validation records | 1098; 330 |
| XB10 overall accuracy | 0.8531073446 (0.85 in the manuscript) |
| LHJ2 overall accuracy | 0.8939393939 (0.89 in the manuscript) |
| XB10 TC F1 | 0.8243243243 |
| LHJ2 TC F1 | 0.5882352941 |
| A114 daily records | 4383 |
| A114 candidate segments; final events | 60; 81 |
| A114 model events in June–November | 50/81, 61.7% |
| Manual reference events in June–November | 58/96, 60.4% |
| Mean standardized Wasserstein, LHJ2 / XB10 | 0.286028 / 1.211292 |
| MMD squared, LHJ2 / XB10 | 0.063717 / 0.603150 |

The checkpoint evaluation requires agreement with archived classifications and maximum probability difference below `1e-5`. It fails visibly if the comparison differs. These outputs verify execution and agreement with the saved experiment; they do not resolve the evaluation-design limitations described below.

## Table 3. Classification performance on XB10 and LHJ2

Table 3 compares four models on each specimen. It reports accuracy for all validation days, and precision, recall and F1 for the TC class.

**Check the three neural networks.** Run this command from the repository root to recalculate the metrics for LSTM, BiLSTM and BiLSTM-Attention from their saved daily predictions. The script checks the values against the original classification reports.

```console
python scripts/paper_baselines.py
```

The command prints six rows (three models for each of two specimens). It also saves the table as `validation_four_metrics.csv` in a timestamped folder under `results/paper_baselines/`. The [original six-row summary](reference_results/paper_baselines/validation_four_metrics.csv) is available for direct inspection.

**Reproduce the two Random Forest rows.** After running `python run.py reproduce`, run one command per specimen.

```console
python run.py rf --sample XB10
python run.py rf --sample LHJ2
```

The two metrics files are in `results/default/rf/`.

**Optional training run.** To repeat the supplementary experiment, run the command below. It trains the LSTM and the BiLSTM without attention on each specimen. For comparison, it reads the BiLSTM-Attention results from the main experiment.

```console
python scripts/paper_baselines.py --retrain
```

## Other analyses

After `prepare` or `reproduce`:

```console
python run.py shap --sample XB10
python run.py shap --sample LHJ2
python -m unittest discover -s tests -v
```

SHAP uses all TC-labelled days in the validation subset, 50 training-background samples, 200 Kernel SHAP samples and 1,000 episode bootstrap replicates. Raw attribution arrays, additivity checks, confidence intervals and figures are saved. Random Forest uses 300 trees, balanced class weights and flattened 9-by-6 windows. Its worker count defaults to one for compatibility with restricted Windows environments; set `rf_n_jobs` in the JSON config to change it.

## Training and ablation experiments

```console
python run.py prepare --run-dir results/retrained
python run.py train --sample XB10 --run-dir results/retrained
python run.py train --sample LHJ2 --run-dir results/retrained
python run.py predict --run-dir results/retrained --model-dir results/retrained/train
python run.py events --run-dir results/retrained
```

Training writes new models and scalers under the selected run directory's `train` folder. Reference models are separate. Set `--model-dir` explicitly to use newly trained models in later analyses. Reusing a run directory and sample overwrites that stage's outputs; use distinct directories for experiments.

For each modern specimen, the first 70% of records in chronological order form the training subset. The final 30% form the validation subset used for early stopping, checkpoint selection and reported performance.

### Tables 4 and 5. Feature and time-window experiments

The supplied configurations `basic_features.json`, `window_3_3.json`, and `window_3_5.json` expose the feature and temporal-window experiments in Tables 4–5. For example:

```console
python run.py prepare --run-dir results/basic --config configs/basic_features.json
python run.py train --sample LHJ2 --run-dir results/basic --config configs/basic_features.json
```

For Tables 4 and 5, train a separate model for each alternative feature set or time window. The supplied reference models were trained with six features and the 5+3 window.

## Files and options

| Path | Contents |
| --- | --- |
| `data/raw` | Supplied daily DGR, DGRV and label workbooks, copied unchanged |
| `data/reference_features` | Supplied precomputed features used for numerical comparison |
| `models/reference` | Supplied BiLSTM weights and fitted standardization objects |
| `reference_results` | Supplied modern classification, training-history and SHAP result files |
| `scripts` | Analysis stages and the supplementary Table 3 script |
| `configs` | Main settings and separately named experiment variants |
| `tests` | Calendar-gap, TDI-window and event-boundary regression checks |
| `docs` | Data dictionary, environment notes, manuscript mapping and verification record |
| `results/default` | Created when running the workflow; generated outputs are not bundled |

`python run.py --help` lists stages. Every stage accepts `--config`, `--run-dir`, and `--model-dir`; sample-specific stages use `--sample XB10` or `--sample LHJ2`. Relative paths are resolved from the current working directory. The internal data paths resolve from the project root. Figures are generated without interactive windows.

Each run saves a timestamped manifest containing the configuration, package versions, platform and completion status, plus per-stage logs. `docs/source_manifest.json` records SHA-256 hashes for bundled data, reference models and reference results, without local machine paths.

## Interpretation and citation

A114 labels are manual growth-anomaly reference markers, not meteorological ground truth. Its dates from 2024 to 2035 are a virtual indexing calendar, not actual fossil calendar years. The event-stage output uses relative years. The model estimates potential TC-related disturbances retrospectively, using both earlier and later growth information.

See [data dictionary](docs/DATA_DICTIONARY.md), [manuscript mapping](docs/MANUSCRIPT_MAPPING.md), and [verification record](docs/VERIFICATION.md). If you use this code, please cite this repository and the accompanying manuscript named above. Publication details and a DOI will be added when available.
## License

The source code is licensed under the Apache License 2.0.
See [LICENSE](LICENSE) for details.

The daily growth records, reference labels and derived TDI features for XB10, LHJ2 and A114 are publicly available in `data/raw` and `data/reference_features`. Please cite the original specimen studies and this repository when using these data. See the [specimen sources and data terms](docs/DATA_DICTIONARY.md#specimen-sources-and-data-terms) for attribution and original access routes.
