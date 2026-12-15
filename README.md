# Leakage-Aware Evaluation of Explainable Phishing Website Detection Models with Cross-Source Transfer Testing

**Authors:** Dhrupa Mistry (corresponding author, dhrupamistry512@gmail.com) and Praveen Sawariya

Code and results for a leakage-aware evaluation of lightweight, explainable
phishing website detection models. Tree ensembles and linear baselines are
evaluated on the UCI Phishing Websites dataset under a group-aware protocol in
which identical feature vectors are never split across training and test
partitions, with bootstrap and cluster-bootstrap uncertainty estimates,
paired statistical tests, SHAP explanation-stability analysis, and a
cross-source transfer test of an eight-feature URL-only model on the
PhreshPhish benchmark, including its official low-base-rate subsets.

## Repository contents

- `Explainable_Phishing_Detection.ipynb` — the full experimental pipeline
  (data audit, group-aware splitting, model comparison, tuning, calibration,
  SHAP stability, cross-source transfer, robustness analyses). A complete
  re-run regenerates the contents of `research_results/`.
- `research_results/` — result tables, figures and predictions produced by
  the notebook, including the `extended_results/` subfolder (multi-seed,
  decomposition and within-PhreshPhish results) and the sampled PhreshPhish
  URL sets:
  - `research_results/extended_results/phreshphish_test_sample_urls.csv` —
    10,000-URL PhreshPhish test sample (4,555 phishing / 5,445 benign,
    seed 42 reservoir sample of the official test split).
  - `research_results/extended_results/phreshphish_train_sample_urls.csv` —
    20,000-URL PhreshPhish training sample (44.7% phishing, no URL overlap
    with the test sample).
- `corrected_transfer/` — cross-source transfer results under the documented
  UCI feature coding (see below), per-seed metrics for the primary and
  sensitivity codings, fixed-split predictions, and `rerun_transfer.py`,
  the script that produces them. Headline transfer result (10 seeds):
  ROC-AUC 0.5738 ± 0.0006, MCC 0.3592 ± 0.0064; fixed split (seed 42):
  accuracy 0.6551, precision 0.9145, recall 0.2678, F1 0.4143,
  ROC-AUC 0.5734, MCC 0.3616.
- `split_indices/` — group-aware split indices for the UCI data
  (`StratifiedGroupKFold`, 5 folds, groups defined by hashing each row's
  30 feature values): the primary seed-42 split (train 8,898 / test 2,157),
  fold-0 splits for all ten seeds, and all five outer folds for seed 42.
- `additional_analyses/` — transfer ROC/PR curves, cluster-bootstrap
  confidence intervals for the baseline models, and evaluation on the
  official PhreshPhish low-base-rate benchmark subsets (all 975 subsets at
  prevalences from 0.05% to 5%), each with its generating script.

## Feature coding for cross-source transfer

URL features extracted from PhreshPhish follow the UCI creators' ternary
coding (Legitimate = +1, Suspicious = 0, Phishing = −1): an IP address, a
long URL, an @ symbol, a prefix/suffix hyphen, multiple subdomains (leading
"www." stripped before counting dots), a shortening service, a double-slash
redirect, or an https token in the host each map to −1; the absence of each
maps to +1; an unparseable URL maps to +1.

## Data sources

- UCI Phishing Websites dataset (repository ID 327):
  https://archive.ics.uci.edu/dataset/327/phishing+websites
- PhreshPhish dataset and benchmark:
  https://huggingface.co/datasets/phreshphish/phreshphish

## Environment

Python 3.13, scikit-learn 1.6.1, SHAP 0.54.1. Later scikit-learn versions do
not reproduce every result exactly. Random state 42 is the primary seed;
ten seeds are used for repeated-split analyses.
