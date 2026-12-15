# Official PhreshPhish low-base-rate benchmark evaluation (2026-12-15)

Model: UCI→PhreshPhish eight-feature transfer model, fixed split seed 42,
primary docs-faithful coding A — identical protocol/extractor to
`workspace/phishing_rerun/rerun_transfer.py` (ExtraTrees 250 trees,
max_features='sqrt', class_weight='balanced', median imputer; threshold 0.5).
Environment: `../venv_benchmark` (Python 3.12, scikit-learn 1.6.1,
pandas 3.1.0, numpy 2.5.4, pyarrow 26.0.1, ucimlrepo 0.0.7).

## Validation gate (before benchmark scoring)
Scoring the saved 10,000-URL sample reproduced the manuscript numbers
exactly: ROC-AUC 0.5734, MCC 0.3616, TPR 0.2678, FPR 0.0209
(TP 1220, FP 114, FN 3335, TN 5331); predicted labels agree 10,000/10,000
with `phreshphish_predictions_fixed42_A.csv`, max |Δprob| 5.6e-17.

## Data accessed
HF `phreshphish/phreshphish` at commit
`eca603e0ecd4f698f8d4d226c088659e72681239` (last modified 2026-10-24,
when the benchmark lists were added; test parquet shards unchanged since
the v1.0.1 upload of 2026-02-09). Benchmark membership: `benchmark/benign.txt`
(90,262, shared by every repetition) + per-repetition phish lists.
URLs/labels/dates read from all 21 `data/test-*.parquet` shards by HTTP
range requests with column projection (sha256, url, label, date):
168,060 test rows scanned, 12.7 MB transferred, HTML never downloaded.
All 118,738 benchmark ids matched exactly once (0 missing benign,
0 missing phish, 0 label mismatches vs the lists, no duplicate sha256).
Benchmark dates: benign 2025-09-08–2025-12-16, phish 2025-09-09–2025-11-06 —
same era as the manuscript's 10,000-URL sample (7,125 of its URLs are in the
benchmark). No version mismatch with the manuscript sample era; the
benchmark lists themselves postdate the sample.

The benchmark pools are filtered subsets of the test split, asymmetrically:
90,262/91,260 benign retained (98.9%) but only 28,476/76,800 phish (37.1%).
That is why benchmark TPR (0.230) and ROC-AUC (0.535) are lower than on the
reservoir sample (0.268 / 0.573): the retained phish pool is harder for this
model (or differently composed); FPR is similar (0.0198 vs 0.0209).
Within each base rate the repetitions' phish sets are disjoint; the benign
set is identical in every repetition, so FP = 1,787 and FPR = 0.0198 in
every repetition and the across-repetition SD reflects phish-subset
variation only (it understates benign-side uncertainty).

## Results (threshold 0.5; mean ± SD across repetitions)

| Rate | Reps | Phish/rep | Precision | Recall | FPR | FA/detection (mean; pooled) | Alerts/10k | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|---|---|
| 0.05% | 586 | 45 | 0.0057 ± 0.0016 | 0.2295 ± 0.0627 | 0.0198 | 187.8 ± 57.9 (173.1) | 199.0 ± 0.3 | 0.5354 ± 0.0420 | 0.0019 ± 0.0007 |
| 0.1% | 296 | 90 | 0.0114 ± 0.0022 | 0.2296 ± 0.0445 | 0.0198 | 90.0 ± 18.7 (86.5) | 200.1 ± 0.4 | 0.5353 ± 0.0289 | 0.0036 ± 0.0010 |
| 0.5% | 59 | 453 | 0.0549 ± 0.0046 | 0.2294 ± 0.0201 | 0.0198 | 17.3 ± 1.6 (17.2) | 208.4 ± 1.0 | 0.5351 ± 0.0131 | 0.0167 ± 0.0021 |
| 1% | 29 | 911 | 0.1047 ± 0.0060 | 0.2294 ± 0.0147 | 0.0198 | 8.6 ± 0.6 (8.6) | 218.9 ± 1.5 | 0.5353 ± 0.0085 | 0.0321 ± 0.0026 |
| 5% | 5 | 4,751 | 0.3799 ± 0.0083 | 0.2305 ± 0.0081 | 0.0198 | 1.6 ± 0.1 (1.6) | 303.3 ± 4.1 | 0.5356 ± 0.0033 | 0.1270 ± 0.0039 |

Benign per repetition: 90,262 throughout. Actual prevalences:
0.0498%, 0.0996%, 0.4994%, 0.9992%, 5.0004%.
Mean FA/detection is a mean of per-repetition ratios; at 0.05% (mean TP
10.3/rep) it is skewed upward vs the pooled ratio (173.1) and median
(178.7) — report pooled or median alongside if used.
Full benchmark (90,262 benign + 28,476 phish, 24.0% prevalence):
precision 0.785, recall 0.230, FPR 0.0198, ROC-AUC 0.535, AP 0.370,
MCC 0.351 (TP 6537, FP 1787, FN 21939, TN 88475).

## vs arithmetic Table 14 (from reservoir-sample TPR 0.268 / FPR 0.021)
Official-benchmark alert burden is worse at every rate, driven by the lower
benchmark TPR (0.230 vs 0.268), partly offset by the slightly lower FPR:
0.05%: precision 0.0057 vs 0.0064 arithmetic, FA/detection 173 pooled
(187.8 mean-of-ratios) vs 156.3; 1%: 0.1047 vs 0.1144, 8.6 vs 7.7;
5%: 0.3799 vs 0.4024, 1.63 vs 1.49. Alerts per 10,000 are slightly lower
than arithmetic (199 vs 211 at 0.05%; 219 vs 234 at 1%; 303 vs 333 at 5%)
because both TPR and FPR are lower — fewer alerts, but a smaller share of
them are true detections.

## Files
- `evaluate_official_benchmark.py` — full script (validation gate asserts
  ROC-AUC 0.5734 / MCC 0.3616 before scoring; benchmark lists read from
  `BENCH_LISTS_DIR` if present, else fetched from HF).
- `benchmark_scores.csv` — 118,738 rows: sha256, url, label, date, prob, pred.
- `per_rep_metrics.csv` — 975 repetitions × metrics (incl. AP, ROC-AUC, MCC).
- `summary_by_rate.csv` — mean/SD/median/range + bootstrap 95% CI of the
  mean (10,000 resamples, seed 42) per rate, plus pooled precision/FA.
- `validation_and_summary.json` — validation, match counts, dates, full
  benchmark, arithmetic comparison. `run.log` — console log.
