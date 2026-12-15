"""Evaluate UCI->PhreshPhish 8-feature transfer model (seed 42, coding A)
on the official PhreshPhish low-base-rate benchmark subsets.

Protocol identical to corrected_transfer/rerun_transfer.py:
- UCI 327 via ucimlrepo; y=1 iff raw label==-1; groups=hash_pandas_object.
- StratifiedGroupKFold(5, shuffle, random_state=42), fold 0 = test;
  train on the other folds.
- Pipeline(median imputer, ExtraTrees(250, max_features='sqrt',
  class_weight='balanced', random_state=42)) on URL8.
- PhreshPhish URLs coded with extract(url, 'A') (docs-faithful).

Validation gate: scoring the saved 10,000-URL sample
(corrected_transfer/phreshphish_predictions_fixed42_A.csv) must
reproduce ROC-AUC 0.5734 / MCC 0.3616 before benchmark scoring.

Benchmark data: HF phreshphish/phreshphish, benchmark/benign.txt shared by
every repetition; benchmark/benchmark-{005,010,050,100,500}/<rep>.txt list
the phishing sha256 ids per repetition. URLs/labels/dates are read from
data/test-*.parquet by HTTP range requests with column projection
(sha256, url, label, date); the html column is never downloaded.

Outputs (this directory):
- benchmark_scores.csv        one row per matched benchmark sample
- per_rep_metrics.csv         one row per repetition, all five base rates
- summary_by_rate.csv         mean/SD/median/range/bootstrap CI per rate
- validation_and_summary.json validation gate + counts + full-benchmark metrics
"""
import io, json, re, sys, hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests
import pyarrow.parquet as pq
from pandas.util import hash_pandas_object
from ucimlrepo import fetch_ucirepo
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             matthews_corrcoef, confusion_matrix)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "corrected_transfer"))
from rerun_transfer import extract, URL8  # noqa: E402  (exact extractor)

OUT = Path(__file__).resolve().parent
HF = "https://huggingface.co/datasets/phreshphish/phreshphish/resolve/main"
RATES = [("benchmark-005", 0.0005), ("benchmark-010", 0.001),
         ("benchmark-050", 0.005), ("benchmark-100", 0.01),
         ("benchmark-500", 0.05)]
SAVED_PRED = str(Path(__file__).resolve().parents[2] / "corrected_transfer" / "phreshphish_predictions_fixed42_A.csv")


class RangeFile(io.RawIOBase):
    """Seekable read-only HTTP range file for pyarrow column projection."""
    def __init__(self, url, session):
        self.s, self.url, self.pos = session, url, 0
        self.bytes_read, self.nreq = 0, 0
        r = session.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.size = int(r.headers["Content-Length"])
    def seekable(self): return True
    def readable(self): return True
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def tell(self): return self.pos
    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        import time as _t
        for attempt in range(5):
            try:
                r = self.s.get(self.url,
                               headers={"Range": f"bytes={self.pos}-{self.pos+n-1}"},
                               timeout=120)
                r.raise_for_status()
                break
            except Exception:
                if attempt == 4:
                    raise
                _t.sleep(5 * (attempt + 1))
        data = r.content
        assert len(data) == n, (len(data), n, r.status_code)
        self.pos += n; self.bytes_read += n; self.nreq += 1
        return data


import os, time
LOCAL_LISTS = Path(os.environ.get("BENCH_LISTS_DIR", "/tmp/phresh_clone/benchmark"))

def fetch_text(session, path):
    # benchmark/*.txt are plain sha256 lists; read local copy if present
    # (shallow clone at same commit as HF API sha; parquet LFS not fetched)
    local = LOCAL_LISTS / Path(path).relative_to("benchmark")
    if local.exists():
        return local.read_text()
    cache = OUT / "lists_cache" / path
    if cache.exists():
        return cache.read_text()
    for attempt in range(5):
        try:
            r = session.get(f"{HF}/{path}", timeout=120)
            r.raise_for_status()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(r.text)
            return r.text
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def train_model():
    ds = fetch_ucirepo(id=327)
    X = ds.data.features.copy()
    y_raw = pd.to_numeric(ds.data.targets.iloc[:, 0], errors="coerce")
    X = X.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    y = (y_raw == -1).astype(int)
    valid = y_raw.notna()
    X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)
    groups = pd.Series(hash_pandas_object(X, index=False).astype("uint64").to_numpy())
    assert X.shape == (11055, 30) and groups.nunique() == 5785, (X.shape, groups.nunique())
    sp = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr, te = next(iter(sp.split(X, y, groups=groups)))  # fold 0 test
    est = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("model", ExtraTreesClassifier(
                        n_estimators=250, max_features="sqrt",
                        class_weight="balanced", random_state=42, n_jobs=-1))])
    est.fit(X.iloc[tr][URL8], y.iloc[tr])
    return est, len(tr), len(te)


def features(urls):
    rows, fb = [], 0
    for u in urls:
        d, f = extract(u, "A")
        rows.append(d); fb += int(f)
    return pd.DataFrame(rows, columns=URL8), fb


def main():
    session = requests.Session()
    meta = session.get("https://huggingface.co/api/datasets/phreshphish/phreshphish",
                       timeout=60).json()
    info = {"accessed_utc": datetime.now(timezone.utc).isoformat(),
            "hf_repo": "phreshphish/phreshphish", "hf_sha": meta.get("sha"),
            "hf_last_modified": meta.get("lastModified")}

    # ---- benchmark membership lists ----
    benign_ids = fetch_text(session, "benchmark/benign.txt").split()
    phish_ids = fetch_text(session, "benchmark/phish.txt").split()
    reps = {}  # rate label -> list of (rep index, [sha,...])
    for folder, rate in RATES:
        # rep count from API siblings
        n = sum(1 for s in meta["siblings"]
                if s["rfilename"].startswith(f"benchmark/{folder}/"))
        lst = [(i, fetch_text(session, f"benchmark/{folder}/{i}.txt").split())
               for i in range(n)]
        reps[folder] = lst
        print(folder, "reps", n, "phish per rep", sorted({len(x[1]) for x in lst}))
    benign_set, phish_set = set(benign_ids), set(phish_ids)
    info["benign_list_n"] = len(benign_ids)
    info["benign_list_unique"] = len(benign_set)
    info["phish_list_n"] = len(phish_ids)
    info["phish_list_unique"] = len(phish_set)
    info["benign_phish_overlap"] = len(benign_set & phish_set)
    for folder, _ in RATES:
        allids = [s for _, ids in reps[folder] for s in ids]
        info[folder] = {"reps": len(reps[folder]),
                        "phish_per_rep": sorted({len(ids) for _, ids in reps[folder]}),
                        "total_phish_slots": len(allids),
                        "unique_phish": len(set(allids)),
                        "all_in_phish_list": set(allids) <= phish_set}
    union = benign_set | phish_set
    print("union benchmark ids", len(union))

    # ---- train + validation gate ----
    est, n_tr, n_te = train_model()
    info["uci_train_n"], info["uci_test_n"] = int(n_tr), int(n_te)
    saved = pd.read_csv(SAVED_PRED)
    Xv, fb = features(saved["url"])
    prob_v = est.predict_proba(Xv)[:, 1]
    pred_v = est.predict(Xv)
    yv = saved["actual"].to_numpy()
    tn, fp, fn, tp = confusion_matrix(yv, pred_v, labels=[0, 1]).ravel()
    val = {"n": len(saved), "roc_auc": float(roc_auc_score(yv, prob_v)),
           "pr_auc_ap": float(average_precision_score(yv, prob_v)),
           "mcc": float(matthews_corrcoef(yv, pred_v)),
           "tpr": float(tp / (tp + fn)), "fpr": float(fp / (fp + tn)),
           "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
           "pred_agreement_with_saved": int((pred_v == saved["predicted"].to_numpy()).sum()),
           "max_abs_prob_diff_vs_saved": float(np.max(np.abs(prob_v - saved["phishing_probability"].to_numpy()))),
           "extractor_fallbacks": int(fb)}
    info["validation_fixed42_A_10k"] = val
    print("VALIDATION", json.dumps(val, indent=2))
    assert round(val["roc_auc"], 4) == 0.5734 and round(val["mcc"], 4) == 0.3616, \
        "validation gate failed - do not score benchmark"

    # ---- projected read of test shards, keep benchmark union ----
    shard_names = sorted(s["rfilename"] for s in meta["siblings"]
                         if re.fullmatch(r"data/test-\d+\.parquet", s["rfilename"]))
    def _shard(name):
        rf = RangeFile(f"{HF}/{name}", requests.Session())
        pf = pq.ParquetFile(rf)
        t = pf.read(columns=["sha256", "url", "label", "date"])
        df = t.to_pandas()
        df = df[df["sha256"].isin(union)]
        print(name, "rows", t.num_rows, "matched", len(df),
              "MB read", round(rf.bytes_read / 1e6, 2), flush=True)
        return df, t.num_rows, rf.bytes_read
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_shard, shard_names))
    frames = [r[0] for r in results]
    total_rows = sum(r[1] for r in results)
    total_bytes = sum(r[2] for r in results)
    bench = pd.concat(frames, ignore_index=True)
    info["test_shards"] = shard_names
    info["test_rows_scanned"] = int(total_rows)
    info["projected_bytes_read"] = int(total_bytes)
    info["matched_rows"] = int(len(bench))
    info["matched_unique_sha"] = int(bench["sha256"].nunique())
    matched = set(bench["sha256"])
    info["missing_benign_ids"] = sorted(benign_set - matched)
    info["missing_phish_ids"] = sorted(phish_set - matched)
    bench["list_label"] = np.where(bench["sha256"].isin(benign_set), "benign", "phish")
    info["label_mismatches_vs_lists"] = int((bench["label"] != bench["list_label"]).sum())
    info["label_counts"] = bench["label"].value_counts().to_dict()
    bench["date"] = pd.to_datetime(bench["date"])
    info["date_range_by_label"] = {
        lab: [str(g["date"].min().date()), str(g["date"].max().date())]
        for lab, g in bench.groupby("label")}
    # overlap with manuscript 10k sample (exact URL string)
    info["benchmark_urls_in_10k_sample"] = int(bench["url"].isin(set(saved["url"])).sum())
    print("matched", len(bench), "unique", bench["sha256"].nunique(),
          "missing benign", len(info["missing_benign_ids"]),
          "missing phish", len(info["missing_phish_ids"]),
          "label mismatches", info["label_mismatches_vs_lists"])

    # ---- score union once ----
    bench = bench.drop_duplicates("sha256").reset_index(drop=True)
    Xb, fb = features(bench["url"])
    bench["prob"] = est.predict_proba(Xb)[:, 1]
    bench["pred"] = est.predict(Xb)
    bench["y"] = (bench["label"] == "phish").astype(int)
    info["benchmark_extractor_fallbacks"] = int(fb)
    info["prob_eq_0.5_count"] = int((bench["prob"] == 0.5).sum())
    bench_out = bench[["sha256", "url", "label", "date", "prob", "pred"]].copy()
    bench_out["date"] = bench_out["date"].dt.date
    bench_out.to_csv(OUT / "benchmark_scores.csv", index=False)

    by_sha = bench.set_index("sha256")
    benign_rows = by_sha.loc[[s for s in benign_ids if s in matched]]
    b_prob = benign_rows["prob"].to_numpy()
    b_pred = benign_rows["pred"].to_numpy()
    FP = int(b_pred.sum()); TN = int(len(b_pred) - FP)
    # benign score distribution for exact AUC/AP per rep
    b_sorted = np.sort(b_prob)
    uniq_b, counts_b = np.unique(b_prob, return_counts=True)
    cum_b_ge = np.cumsum(counts_b[::-1])[::-1]  # benign >= uniq_b[i]

    def rep_metrics(phish_sha_list):
        rows = by_sha.loc[[s for s in phish_sha_list if s in matched]]
        p_prob = rows["prob"].to_numpy(); p_pred = rows["pred"].to_numpy()
        TP = int(p_pred.sum()); FN = int(len(p_pred) - TP)
        n_phish, n_ben = len(p_pred), len(b_pred)
        prec = TP / (TP + FP) if TP + FP else 0.0
        # ROC-AUC: mean over phish of P(benign<phish)+0.5*P(equal)
        lt = np.searchsorted(b_sorted, p_prob, side="left")
        le = np.searchsorted(b_sorted, p_prob, side="right")
        auc = float(np.mean((lt + 0.5 * (le - lt)) / n_ben))
        # AP with sklearn threshold grouping (distinct phish thresholds desc)
        order = np.argsort(-p_prob)
        ps = p_prob[order]
        # cumulative TP at each distinct threshold
        distinct = np.r_[True, ps[1:] != ps[:-1]]
        tp_cum = np.flatnonzero(distinct)
        tp_at = np.r_[tp_cum[1:], len(ps)]  # phish >= threshold
        thr = ps[distinct]
        idx = np.searchsorted(uniq_b, thr, side="left")
        fp_at = np.where(idx < len(uniq_b), cum_b_ge[np.minimum(idx, len(uniq_b) - 1)], 0)
        prec_at = tp_at / (tp_at + fp_at)
        recall_step = np.diff(np.r_[0, tp_at]) / n_phish
        ap = float(np.sum(recall_step * prec_at))
        mcc = float(matthews_corrcoef(
            np.r_[np.ones(n_phish, dtype=int), np.zeros(n_ben, dtype=int)],
            np.r_[p_pred, b_pred])) if 0 < TP + FP < n_phish + n_ben else 0.0
        return {"n_benign": n_ben, "n_phish": n_phish,
                "n_total": n_ben + n_phish,
                "prevalence": n_phish / (n_ben + n_phish),
                "TP": TP, "FP": FP, "FN": FN, "TN": TN,
                "precision": prec, "recall_tpr": TP / n_phish if n_phish else np.nan,
                "fpr": FP / n_ben,
                "false_alarms_per_detection": FP / TP if TP else np.inf,
                "alerts_per_10000": (TP + FP) / (n_ben + n_phish) * 10000,
                "roc_auc": auc, "pr_auc_ap": ap, "mcc": mcc}

    # sanity: AP/AUC helpers vs sklearn on first 1% rep
    chk_ids = reps["benchmark-100"][0][1]
    chk = rep_metrics(chk_ids)
    y_chk = np.r_[np.ones(len(chk_ids), dtype=int), np.zeros(len(b_prob), dtype=int)]
    s_chk = np.r_[by_sha.loc[chk_ids, "prob"].to_numpy(), b_prob]
    info["helper_check_benchmark100_rep0"] = {
        "auc_helper": chk["roc_auc"], "auc_sklearn": float(roc_auc_score(y_chk, s_chk)),
        "ap_helper": chk["pr_auc_ap"], "ap_sklearn": float(average_precision_score(y_chk, s_chk))}

    rows = []
    for folder, rate in RATES:
        for i, ids in reps[folder]:
            m = rep_metrics(ids)
            m.update({"folder": folder, "nominal_rate": rate, "rep": i,
                      "phish_ids_listed": len(ids),
                      "phish_ids_matched": m["n_phish"]})
            rows.append(m)
    per_rep = pd.DataFrame(rows)
    per_rep.to_csv(OUT / "per_rep_metrics.csv", index=False)

    full = rep_metrics(phish_ids)
    info["full_benchmark"] = full
    print("FULL BENCHMARK", json.dumps(full, indent=2))

    # ---- summary per rate ----
    rng = np.random.default_rng(42)
    metrics = ["precision", "recall_tpr", "fpr", "false_alarms_per_detection",
               "alerts_per_10000", "roc_auc", "pr_auc_ap", "mcc"]
    summ = []
    for folder, rate in RATES:
        g = per_rep[per_rep["folder"] == folder]
        row = {"folder": folder, "nominal_rate": rate, "n_reps": len(g),
               "n_benign": int(g["n_benign"].iloc[0]),
               "n_phish_per_rep": int(g["n_phish"].iloc[0]),
               "prevalence_actual": float(g["prevalence"].iloc[0]),
               "FP_per_rep": int(g["FP"].iloc[0]),
               # pooled across reps (avoids mean-of-ratios skew at tiny TP)
               "pooled_precision": float(g["TP"].sum() /
                                         (g["TP"].sum() + len(g) * g["FP"].iloc[0])),
               "pooled_false_alarms_per_detection": float(
                   len(g) * g["FP"].iloc[0] / g["TP"].sum())}
        for m in metrics:
            v = g[m].to_numpy(dtype=float)
            row[f"{m}_mean"] = float(np.mean(v))
            row[f"{m}_sd"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            row[f"{m}_median"] = float(np.median(v))
            row[f"{m}_min"] = float(np.min(v)); row[f"{m}_max"] = float(np.max(v))
            boots = np.mean(rng.choice(v, size=(10000, len(v)), replace=True), axis=1)
            row[f"{m}_mean_ci95_lo"] = float(np.percentile(boots, 2.5))
            row[f"{m}_mean_ci95_hi"] = float(np.percentile(boots, 97.5))
        summ.append(row)
    summary = pd.DataFrame(summ)
    summary.to_csv(OUT / "summary_by_rate.csv", index=False)
    print(summary[["folder", "n_reps", "n_phish_per_rep", "precision_mean",
                   "precision_sd", "recall_tpr_mean", "fpr_mean",
                   "false_alarms_per_detection_mean", "alerts_per_10000_mean",
                   "roc_auc_mean", "pr_auc_ap_mean"]].round(4).to_string(index=False))

    # arithmetic Table 14 comparison from validation TPR/FPR
    arith = {}
    for pi in (0.0005, 0.001, 0.005, 0.01, 0.05):
        prec = val["tpr"] * pi / (val["tpr"] * pi + val["fpr"] * (1 - pi))
        arith[str(pi)] = {"precision": prec, "fa_per_detection": (1 - prec) / prec,
                          "alerts_per_10000": (val["tpr"] * pi + val["fpr"] * (1 - pi)) * 10000}
    info["arithmetic_from_10k_tpr_fpr"] = arith

    with open(OUT / "validation_and_summary.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    print("wrote outputs to", OUT)


if __name__ == "__main__":
    main()
