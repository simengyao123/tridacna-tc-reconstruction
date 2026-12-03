# Scientific and implementation notes

## Chronological validation

For each modern specimen, training uses the first 70% of the chronological record. The training loop evaluates TC-class F1 on the final 30% after each epoch and saves a checkpoint when its validation F1 improves by more than `1e-4` (patience 10). Section 2.4.2 reports performance on the same validation subset used to select the checkpoint. The scaler is fitted on training rows, and sequence windows are constructed separately within each subset. The TC-specific SHAP analysis uses every TC-labelled day in the same subset.

## Temporal feature overlap

The 14-day TDI uses seven preceding days, the target day and six following days. It is computed before the chronological partition. Near that boundary, descriptors can contain raw growth observations from the other partition. Although labels are not used to calculate TDI and retrospective context is intentional, this is not strict raw-observation separation. An independent temporal evaluation needs a stated boundary policy and possibly an embargo determined from both TDI and sequence context. It must be addressed together with any new validation protocol, not by silently changing the reproducibility release.

## Starting data and transfer interpretation

Existing DGRV columns and labels are preserved. Upstream measurement, DGRV generation, and meteorological matching are outside the supplied code. Section 2.2.2 describes a common 500 km proximity criterion for modern TC labels and cites specimen-specific matching procedures. The workflow reads the resulting labels directly. See the [data dictionary](DATA_DICTIONARY.md#specimen-sources-and-data-terms) for the source studies and data terms. Fossil manual markers are not independent ground truth; use reconstructed monthly/seasonal consistency language, not fossil classification accuracy.

## Numerical and boundary details

The repository documents 14-day TDI alignment, endpoint replication, ddof choices, FFT bin selection, entropy bins, smoothing and split/merge order. These details are needed to reproduce results even when not obvious from the paper's formulas. A114 virtual dates include Gregorian leap days and must not be interpreted as historical CE dates.

## Packaging changes

Hard-coded `lwtest` paths were replaced with portable project paths and a shared JSON configuration. Feature/date/label lookup now uses names, fixing the XB10 column-order issue and the risk of using `edge_flag` as the label. A114 output uses `reference_label` instead of `true_label`. Interactive display calls were removed and feature plots are explicitly saved. The supplementary recurrent-model comparison retains the authors' original Chinese comments and diagnostic output. Random Forest defaults to one worker because the original `n_jobs=-1` path failed under restricted Windows process/pipe permissions. This does not change its statistical parameters.

Function logic was preserved except for these explicit input/output and execution changes. The user's original files were not edited. Bundled data, reference models and reference results are hashed in `source_manifest.json`. Checkpoint inference and numerical-feature comparisons provide the principal regression evidence. New training results are not substituted for the supplied manuscript checkpoints.
