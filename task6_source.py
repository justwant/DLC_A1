# %% [markdown]
# # DLC Assignment 1 — Task 6: Leakage experiment
#
# Run this notebook **after** `DLC_A1.ipynb` (it reads `artifacts/results.json` for the clean-pipeline results and the tuned
# hyper-parameters). It runs in its own kernel so that the raw data can be reloaded within 8 GB of RAM.
#
# **Naive (deliberately leaky) pipeline:** no deduplication, no column cleaning (Destination Port and duplicated columns kept),
# imputer and scaler fitted on **all** rows, random split of the raw rows (70/15/15).
# Same model as in the clean pipeline (HistGradientBoosting, same hyper-parameters, same seed) and the same threshold rule
# (maximum F1 on the naive validation set).

# %%
import os, glob, json, time, gc, platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix

DATA_DIR = os.environ.get("CIC_DATA_DIR", os.path.join("data", "MachineLearningCVE"))
OUT_DIR = "artifacts"
SEED = 42
BENIGN_FRAC = float(os.environ.get("BENIGN_FRAC", 1.0))   # must be the same value as in DLC_A1.ipynb
np.random.seed(SEED)
with open(f"{OUT_DIR}/results.json") as f:
    RESULTS = json.load(f)
best_hgb = RESULTS["task3"]["best_hgb"]
clean_hgb = RESULTS["task5"]["test_per_model"]["HistGradientBoosting"]
print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)
print("HGB hyper-parameters from Task 3:", best_hgb)

# %%
# Same loader as in DLC_A1.ipynb (Task 1)
DAY_OF_FILE = {"Monday": "Mon", "Tuesday": "Tue", "Wednesday": "Wed",
               "Thursday-WorkingHours-Morning": "Thu-AM", "Thursday-WorkingHours-Afternoon": "Thu-PM",
               "Friday-WorkingHours-Morning": "Fri-AM", "Friday-WorkingHours-Afternoon-PortScan": "Fri-PM-PortScan",
               "Friday-WorkingHours-Afternoon-DDos": "Fri-PM-DDoS"}

def day_of(path):
    name = os.path.basename(path)
    for key in sorted(DAY_OF_FILE, key=len, reverse=True):
        if name.startswith(key): return DAY_OF_FILE[key]
    raise ValueError(name)

def load_raw(data_dir=DATA_DIR, benign_frac=BENIGN_FRAC, seed=SEED):
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    assert len(files) == 8, f"expected 8 CSV files in {data_dir}, found {len(files)}"
    frames = []
    for f in files:
        cols = pd.read_csv(f, nrows=0, encoding="utf-8", encoding_errors="replace").columns
        part = pd.read_csv(f, dtype={c: np.float32 for c in cols if c.strip() != "Label"},
                           encoding="utf-8", encoding_errors="replace", low_memory=False)
        part.columns = part.columns.str.strip()
        part["day"] = day_of(f)
        if benign_frac < 1.0:
            ben = part["Label"].eq("BENIGN")
            part = part[~ben | (np.random.default_rng(seed).random(len(part)) < benign_frac)]
        frames.append(part)
    return pd.concat(frames, ignore_index=True)

def max_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1)); return float(t[i]), float(f1[i])

def metrics_at(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return {"PR_AUC": float(average_precision_score(y, s)), "ROC_AUC": float(roc_auc_score(y, s)),
            "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "precision": prec, "recall": rec,
            "FPR": fp / (fp + tn), "accuracy": (tp + tn) / len(y), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}

# %% [markdown]
# ## 6.1 The naive pipeline (code that must NOT be used for real results)

# %%
raw = load_raw()
RAW_FEATS = [c for c in raw.columns if c not in ("Label", "day")]   # all 78 columns, incl. Destination Port and Fwd Header Length.1
y_raw = (raw["Label"] != "BENIGN").astype(np.int8).to_numpy()
raw_label = raw["Label"].to_numpy()
raw_hash = pd.util.hash_pandas_object(raw[RAW_FEATS], index=False).to_numpy()   # for the copy count below
Xn = raw[RAW_FEATS].to_numpy(dtype=np.float32)
del raw; _ = gc.collect()
Xn[np.isinf(Xn)] = np.nan
print(f"raw rows: {len(y_raw):,} | features: {len(RAW_FEATS)} (no deduplication, no column cleaning)")

# LEAK 1: imputer and scaler are fitted on ALL rows (train + validation + test) before splitting
naive_prep = Pipeline([("impute", SimpleImputer(strategy="median", copy=False)),
                       ("scale", StandardScaler(copy=False))])
Xn = naive_prep.fit_transform(Xn)

# LEAK 2: random split of the raw rows -> exact duplicates fall on both sides
idx = np.arange(len(y_raw))
n_train, n_tmp = train_test_split(idx, test_size=0.30, random_state=SEED)
n_val, n_test = train_test_split(n_tmp, test_size=0.50, random_state=SEED)
X_val_n, X_test_n = Xn[n_val], Xn[n_test]
X_train_n = Xn[n_train]
del Xn; _ = gc.collect()
print(f"naive split sizes: train {len(n_train):,} | val {len(n_val):,} | test {len(n_test):,}")

# %% [markdown]
# ## 6.2 How many naive test rows have an exact copy in the naive training set?

# %%
train_hashes = set(raw_hash[n_train])
has_copy = np.fromiter((h in train_hashes for h in raw_hash[n_test]), bool, len(n_test))
copy_table = pd.DataFrame({"test_rows": pd.Series(raw_label[n_test]).value_counts(),
                           "with_copy_in_train": pd.Series(raw_label[n_test][has_copy]).value_counts()}).fillna(0).astype(int)
copy_table["share_%"] = (100 * copy_table["with_copy_in_train"] / copy_table["test_rows"]).round(2)
copy_table = copy_table.sort_values("test_rows", ascending=False)
copy_table.loc["Total"] = [len(n_test), int(has_copy.sum()), round(100 * has_copy.mean(), 2)]
print(f"naive test rows with an exact copy (same 78-feature vector) in the naive training set: "
      f"{has_copy.sum():,} of {len(n_test):,} ({100*has_copy.mean():.2f} %)")
print(f"  attack rows: {has_copy[y_raw[n_test]==1].sum():,} of {(y_raw[n_test]==1).sum():,} | "
      f"benign rows: {has_copy[y_raw[n_test]==0].sum():,} of {(y_raw[n_test]==0).sum():,}")
display(copy_table)
del train_hashes; _ = gc.collect()

# %% [markdown]
# ## 6.3 Train the same model on the naive pipeline and compare with the clean pipeline

# %%
t0 = time.perf_counter()
naive_model = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=SEED, **best_hgb)
naive_model.fit(X_train_n, y_raw[n_train])
naive_time = time.perf_counter() - t0
naive_thr, _ = max_f1_threshold(y_raw[n_val], naive_model.predict_proba(X_val_n)[:, 1])   # threshold on naive validation
s_test_n = naive_model.predict_proba(X_test_n)[:, 1]
naive = metrics_at(y_raw[n_test], s_test_n, naive_thr)
# copies vs non-copies inside the naive test set
naive_copy = metrics_at(y_raw[n_test][has_copy], s_test_n[has_copy], naive_thr)
naive_nocopy = metrics_at(y_raw[n_test][~has_copy], s_test_n[~has_copy], naive_thr)

keys = ["PR_AUC", "ROC_AUC", "F1", "precision", "recall", "FPR", "accuracy", "TP", "FP", "FN", "TN"]
side = pd.DataFrame({"naive (leaky)": {k: naive[k] for k in keys},
                     "clean (ours)": {k: clean_hgb[k] for k in keys}})
side["difference (naive - clean)"] = side["naive (leaky)"] - side["clean (ours)"]
side.loc["train_time_s"] = [naive_time, clean_hgb["train_time_s"], naive_time - clean_hgb["train_time_s"]]
side.loc["test_rows"] = [len(n_test), clean_hgb["TP"] + clean_hgb["FP"] + clean_hgb["FN"] + clean_hgb["TN"], np.nan]
display(side.round(5))
side.to_csv(f"{OUT_DIR}/task6_naive_vs_clean.csv"); copy_table.to_csv(f"{OUT_DIR}/task6_copies_per_label.csv")

# %% [markdown]
# ## 6.4 Two opposite effects inside the naive test set
# The naive pipeline differs from the clean one in two ways: (a) **leakage** — test rows with an exact copy in training, the
# Destination Port shortcut and preprocessing fitted on all rows — which makes the scores *higher*; and (b) **label noise** —
# conflicting duplicates (identical feature vectors with different labels) are not removed, which makes some errors unavoidable
# and the scores *lower*. The table separates the naive test rows into these groups.

# %%
labels_per_vec = pd.Series(raw_label).groupby(raw_hash).nunique()
conflict_hashes = set(labels_per_vec.index[labels_per_vec > 1])
in_conf = np.fromiter((h in conflict_hashes for h in raw_hash[n_test]), bool, len(n_test))
y_t = y_raw[n_test]
parts = {"all naive test rows": np.ones(len(n_test), bool),
         "rows WITH a copy in train": has_copy,
         "rows WITHOUT a copy": ~has_copy,
         "rows of conflicting vectors": in_conf,
         "without conflicting vectors": ~in_conf,
         "without conflicts and copies": ~in_conf & ~has_copy}
decomp = pd.DataFrame({k: {"rows": int(m.sum()), **metrics_at(y_t[m], s_test_n[m], naive_thr)} for k, m in parts.items()}).T
decomp = decomp[["rows", "PR_AUC", "F1", "precision", "recall", "FPR", "TP", "FP", "FN", "TN"]]
display(decomp.round(5))
print(f"false positives of the naive model that come from conflicting vectors: "
      f"{int(decomp.loc['rows of conflicting vectors', 'FP'])} of {naive['FP']}")
decomp.to_csv(f"{OUT_DIR}/task6_decomposition.csv")

# %%
RESULTS["task6"] = {"decomposition": decomp.to_dict(orient="index"),"naive_test_rows": int(len(n_test)), "naive_test_rows_with_copy_in_train": int(has_copy.sum()),
    "naive_attack_rows_with_copy": int(has_copy[y_raw[n_test] == 1].sum()),
    "naive_benign_rows_with_copy": int(has_copy[y_raw[n_test] == 0].sum()),
    "naive_threshold": naive_thr, "naive": naive, "naive_on_copies": naive_copy, "naive_on_non_copies": naive_nocopy,
    "naive_train_time_s": naive_time, "copies_per_label": copy_table.to_dict(orient="index")}
with open(f"{OUT_DIR}/results.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
print("Task 6 results added to", f"{OUT_DIR}/results.json")
