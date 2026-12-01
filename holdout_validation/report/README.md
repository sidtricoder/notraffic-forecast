# Report with the holdout-tuned polynomial models

`NoTraffic_Report_holdout.pdf` is the project report with the two polynomial models replaced by their
holdout-tuned versions (`poly_enet_holdout`, `pca_poly_enet_holdout`: tuned on the 2017 validation year, no
cross-validation). Everything else in the report is unchanged. Nothing outside `holdout_validation/` is written.

## Run (from the project root)

```bash
python holdout_validation/run_holdout.py                      # if not done yet: tune, refit, test
python holdout_validation/report/recompute_report_inputs.py   # tables, figures and numbers (~5 min, mostly timing)
python holdout_validation/report/build_report_holdout.py      # the PDF
```

`recompute_report_inputs.py --skip-efficiency` skips the timing step (quick check only).

## What is recomputed, and how

| Report item | Method (same code as) | Output in `assets/` |
|---|---|---|
| Final results table (Section 8) | `src/results_table.py` with the polynomial predictions swapped | `models/final_results.csv`, `.md` |
| Paired differences, degree scores (Section 8) | `src.evaluate.bootstrap_improvement`; `results/*_by_degree.csv` | `report_numbers.json` |
| Peak under-prediction (Section 9.1) | notebook 07 | `report_numbers.json` |
| Segment table, Figure 6, snow and sudden-change text (9.2) | notebook 08 | `analysis/error_analysis/` |
| Figure 7, group-importance table, importance text (9.3) | notebook 09 (same 600-hour sample and seeds) | `analysis/model_explainability/` |
| Efficiency table and Figure 8 (9.4) | notebook 10 | `analysis/model_efficiency/` |

Rows for the five tree models are copied unchanged from the original CSVs. Before writing, the script runs the same
code on the 5-fold-CV polynomial models (archived in `holdout_validation/cv_original/`) and checks it against the
CSVs published with them (final table, segment metrics, permutation and group importance). Each check prints
`reproduced` with the largest difference (about 1e-13).

Since 2026-12-01 the main pipeline uses these models too, so `docs/Report/NoTraffic_Report.pdf` (built by
`docs/Report/build_report.py` from `docs/assets/`) shows the same results. This folder remains the self-contained
record of the switch.

`build_report_holdout.py` is `docs/Report/build_report.py` with three changes: polynomial-related tables and figures come from
`assets/`; every number about the polynomial models in the text comes from `report_numbers.json`; and the sentences
that described cross-validation now describe the holdout protocol. Figures 1–5 do not involve the polynomial models and
are the originals. The script checks the qualitative statements in the text (e.g. "second only to Random Forest") against the
new numbers and stops if a re-run changes them.

## Efficiency timings

Timings depend on the machine. The other five models were timed on the team laptop (notebook 10). To make the
polynomial rows comparable from any machine, the script also re-times the *original* CV polynomial models in the
same run and scales each holdout timing by (published laptop timing ÷ this run's timing of the CV model). On the
laptop that factor is about 1. Raw timings, factors and reported values are in `timing_check` in `report_numbers.json`;
`--no-calibration` reports raw timings instead. The current files were produced on a different machine, so the
two polynomial timing rows are calibrated estimates. Single-request latency is the noisiest (its factor varied
between about 2.9 and 4.7 across runs). Re-running both scripts on the laptop gives directly measured values.
