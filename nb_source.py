# %% [markdown]
# # DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection
#
# **Course:** Deep Learning in Cybersecurity (DLC), Weeks 1–2 · **Dataset:** CIC-IDS2017, `MachineLearningCSV.zip`
#
# **Task:** binary classification of network flows, `BENIGN = 0`, every attack label `= 1`.
# The original attack label is kept in the column `Label` for per-attack analysis.
#
# Run this notebook **top to bottom** (Kernel → Restart & Run All). Every number in the report comes from an output of this notebook;
# nothing is hard-coded. All results, figures and the split manifest are written to `artifacts/` and `figures/`.
#
# | Part | Task | Section |
# |---|---|---|
# | Data preparation | Task 1 Data audit · Task 2 Cleaning and leakage-free splits | §1, §2 |
# | Models | Task 3 Classical baselines · Task 4 MLP in PyTorch | §3, §4 |
# | Evaluation | Task 5 Test evaluation and error analysis | §5 |
# | Leakage | Task 6 Leakage experiment | second notebook `DLC_A1_task6_leakage.ipynb` |

# %% [markdown]
# ## 0. Setup: configuration, seeds, versions and hardware

# %%
import os, glob, json, time, re, gc, copy, random, platform, hashlib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import sklearn
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, ConfusionMatrixDisplay)

# ---------------- configuration ----------------
DATA_DIR = os.environ.get("CIC_DATA_DIR", os.path.join("data", "MachineLearningCVE"))  # folder with the 8 CSV files
OUT_DIR, FIG_DIR = "artifacts", "figures"
SEED = 42                      # global seed (NumPy, PyTorch, scikit-learn, Python)
MLP_SEEDS = [42, 43, 44]       # Task 4: final MLP configuration is run with 3 seeds
TUNE_N = 300_000               # Task 3: size of the stratified training subsample used ONLY for hyper-parameter search
KEEP_DST_PORT = False          # Task 2: Destination Port is dropped (see justification in §2.1)
BENIGN_FRAC = float(os.environ.get("BENIGN_FRAC", 1.0))  # 1.0 = full data. If your PC runs out of RAM, set e.g. 0.5 and REPORT it (keeps all attacks)
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(FIG_DIR, exist_ok=True)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
set_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

def total_ram_gb():
    try:
        import psutil; return round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        try: return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except Exception: return "unknown"

ENV = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
       "scikit-learn": sklearn.__version__, "torch": torch.__version__, "matplotlib": matplotlib.__version__,
       "os": platform.platform(), "cpu": platform.processor() or platform.machine(),
       "cpu_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(), "ram_gb": total_ram_gb(),
       "seeds": {"global": SEED, "mlp": MLP_SEEDS}, "benign_frac": BENIGN_FRAC}
RESULTS = {"env": ENV}
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
for k, v in ENV.items(): print(f"{k:14s} {v}")

# %% [markdown]
# ## 1. Task 1 — Data audit
# The audit only **describes** the data; no feature is chosen here by its relationship with the label.
#
# ### 1.1 Load the eight CSV files
# Column names are stripped, numeric columns are read as `float32` (≈1 GB instead of ≈2.5 GB),
# a `day` column records the source file and `row_id` is the position in the concatenated raw data
# (files in alphabetical order) — the split manifest refers to this id.

# %%
DAY_OF_FILE = {"Monday": "Mon", "Tuesday": "Tue", "Wednesday": "Wed",
               "Thursday-WorkingHours-Morning": "Thu-AM", "Thursday-WorkingHours-Afternoon": "Thu-PM",
               "Friday-WorkingHours-Morning": "Fri-AM", "Friday-WorkingHours-Afternoon-PortScan": "Fri-PM-PortScan",
               "Friday-WorkingHours-Afternoon-DDos": "Fri-PM-DDoS"}
DAY_ORDER = list(DAY_OF_FILE.values())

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
        if benign_frac < 1.0:  # optional reduced copy: keep every attack row, sample benign rows
            ben = part["Label"].eq("BENIGN")
            keep = ~ben | (np.random.default_rng(seed).random(len(part)) < benign_frac)
            part = part[keep]
        frames.append(part)
    out = pd.concat(frames, ignore_index=True)
    out["day"] = pd.Categorical(out["day"], categories=DAY_ORDER)
    out.index.name = "row_id"
    return out

t0 = time.perf_counter()
df = load_raw()
FEATS = [c for c in df.columns if c not in ("Label", "day")]
print(f"loaded in {time.perf_counter()-t0:.1f} s | rows = {len(df):,} | features = {len(FEATS)} | "
      f"memory = {df.memory_usage(deep=True).sum()/2**30:.2f} GB")
print("dtypes:", df[FEATS].dtypes.value_counts().to_dict())

# %% [markdown]
# ### 1.2 Label distribution per day and per attack label

# %%
n_label_nan = int(df["Label"].isna().sum())
label_by_day = pd.crosstab(df["Label"], df["day"], margins=True, margins_name="Total")
display(label_by_day)
label_counts = df["Label"].value_counts().rename("rows").to_frame()
label_counts["share_%"] = (100 * label_counts["rows"] / len(df)).round(4)
display(label_counts)
attack_share = (df["Label"] != "BENIGN").mean()
print(f"rows without a label: {n_label_nan} | attack share (binary label 1): {100*attack_share:.2f} %")

fig, ax = plt.subplots(figsize=(10, 4.5))
day_bin = pd.crosstab(df["day"], np.where(df["Label"] == "BENIGN", "Benign (0)", "Attack (1)"))
day_bin[["Benign (0)", "Attack (1)"]].plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_yscale("log"); ax.set_xlabel("Capture session (source file)"); ax.set_ylabel("Number of flows (log scale)")
ax.set_title("Fig. 1. Benign and attack flows per capture session (raw data)"); plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig1_label_per_day.png", dpi=150); plt.show()

# %% [markdown]
# ### 1.3 Duplicates and conflicting labels
# Every feature vector is hashed with `pd.util.hash_pandas_object(..., index=False)` (`day` is ignored).
# *Exact duplicate* = same features **and** same label as an earlier row; *conflicting duplicate* = same features, different labels.

# %%
feat_hash = pd.util.hash_pandas_object(df[FEATS], index=False).to_numpy()
hl = pd.DataFrame({"h": feat_hash, "label": df["Label"].to_numpy(), "day": df["day"].to_numpy()})
dup_exact = hl.duplicated(subset=["h", "label"]).to_numpy()          # all features + label
n_labels_per_vec = hl.groupby("h")["label"].nunique()
conflict_vecs = n_labels_per_vec.index[n_labels_per_vec > 1]
in_conflict = hl["h"].isin(conflict_vecs).to_numpy()
print(f"exact duplicate rows (features + label): {dup_exact.sum():,}  ({100*dup_exact.mean():.2f} % of rows)")
print(f"duplicate feature vectors ignoring label: {hl.duplicated(subset=['h']).sum():,}")
print(f"feature vectors with conflicting labels: {len(conflict_vecs):,}  (rows involved: {in_conflict.sum():,})")
conf_pairs = (hl[in_conflict].groupby("h")["label"].apply(lambda s: " | ".join(sorted(s.unique())))
              .value_counts().rename("vectors").to_frame())
display(conf_pairs.head(15))
dup_by_label = pd.DataFrame({"rows": df["Label"].value_counts(),
                             "exact_dup_rows": pd.Series(dup_exact, index=df.index).groupby(df["Label"]).sum(),
                             "conflict_rows": pd.Series(in_conflict, index=df.index).groupby(df["Label"]).sum()})
dup_by_label["dup_%"] = (100 * dup_by_label["exact_dup_rows"] / dup_by_label["rows"]).round(2)
display(dup_by_label.sort_values("rows", ascending=False))

# %% [markdown]
# ### 1.4 Invalid values, negative values, constant and identical columns, label encoding

# %%
nan_cnt, inf_cnt, neg_cnt = {}, {}, {}
row_nan = np.zeros(len(df), bool); row_inf = np.zeros(len(df), bool); row_neg = np.zeros(len(df), bool)
for c in FEATS:
    a = df[c].to_numpy()
    isn, isi, isneg = np.isnan(a), np.isinf(a), a < 0
    nan_cnt[c], inf_cnt[c], neg_cnt[c] = int(isn.sum()), int(isi.sum()), int(isneg.sum())
    row_nan |= isn; row_inf |= isi; row_neg |= isneg
invalid = pd.DataFrame({"NaN": nan_cnt, "Infinity": inf_cnt})
display(invalid[(invalid > 0).any(axis=1)])
# Every CICFlowMeter feature is a count, a length, a duration/inter-arrival time, a rate or a TCP window size,
# so none of them can be negative by definition.
neg = pd.Series(neg_cnt, name="negative values")
display(neg[neg > 0].to_frame())

constant_cols = [c for c in FEATS if df[c].nunique(dropna=False) <= 1]
groups = {}
for c in FEATS:
    groups.setdefault(hashlib.md5(np.ascontiguousarray(df[c].to_numpy()).tobytes()).hexdigest(), []).append(c)
IDENT_GROUPS = [g for g in groups.values() if len(g) > 1]
for g in IDENT_GROUPS:  # confirm the hash match with an exact comparison
    assert all(np.array_equal(df[g[0]].to_numpy(), df[c].to_numpy(), equal_nan=True) for c in g[1:])
print(f"constant columns ({len(constant_cols)}): {constant_cols}")
print("groups of identical columns:")
for g in IDENT_GROUPS: print("   ", g)

bad_labels = sorted(l for l in df["Label"].dropna().unique() if not l.isascii())
print("labels with broken (non-ASCII) characters:", bad_labels,
      "| rows:", int(df["Label"].isin(bad_labels).sum()))
print("Destination Port — distinct values per attack label (port as a shortcut):")
display(df.groupby("Label")["Destination Port"].agg(distinct_ports="nunique",
        top_port=lambda s: s.mode().iloc[0], top_port_share=lambda s: round(s.value_counts(normalize=True).iloc[0], 3)))

# %% [markdown]
# ### 1.5 Audit table (per finding, with conclusion) and per-day breakdown

# %%
n_ident_extra = sum(len(g) - 1 for g in IDENT_GROUPS)
audit = pd.DataFrame([
    ("Rows / features", f"{len(df):,} rows, {len(FEATS)} features", "Large tabular dataset; float32 needed to fit in RAM."),
    ("Rows without a label", f"{n_label_nan:,}", "Empty rows (if any) are not flows and must be removed."),
    ("Class balance", f"{100*attack_share:.2f} % attack", "Imbalanced: accuracy is misleading, use PR-AUC/recall/FPR."),
    ("Exact duplicate rows", f"{dup_exact.sum():,} ({100*dup_exact.mean():.1f} %)",
     "Random split would test on rows seen in training -> remove BEFORE splitting."),
    ("Conflicting duplicates", f"{len(conflict_vecs):,} vectors / {in_conflict.sum():,} rows",
     "Same input, different label: label noise; cannot be learned -> drop."),
    ("NaN values", f"{sum(nan_cnt.values()):,} in {sum(v>0 for v in nan_cnt.values())} column(s)",
     "Must be imputed; imputer fitted on training data only."),
    ("Infinity values", f"{sum(inf_cnt.values()):,} in {sum(v>0 for v in inf_cnt.values())} column(s)",
     "Division by zero in rate features -> treat as missing."),
    ("Negative values", f"{int(row_neg.sum()):,} rows in {int((neg>0).sum())} column(s)",
     "Physically impossible (or -1 = 'not observed' window) -> clip at 0 + flag."),
    ("Constant columns", f"{len(constant_cols)}", "No information; removed by a train-fitted VarianceThreshold."),
    ("Identical columns", f"{len(IDENT_GROUPS)} groups, {n_ident_extra} redundant columns",
     "Exact copies (incl. Fwd Header Length.1) add no information -> drop before deduplication."),
    ("Broken label strings", f"{len(bad_labels)} labels, {int(df['Label'].isin(bad_labels).sum()):,} rows",
     "Encoding error in 'Web Attack – ...' -> repair the strings."),
    ("Destination Port", "feature present", "Attack-specific ports allow a shortcut -> dropped."),
], columns=["Finding", "Count", "Conclusion"])
display(audit)

per_day = pd.DataFrame({
    "rows": df.groupby("day", observed=False).size(),
    "attack_rows": (df["Label"] != "BENIGN").groupby(df["day"], observed=False).sum(),
    "exact_dup_rows": pd.Series(dup_exact, index=df.index).groupby(df["day"], observed=False).sum(),
    "conflict_rows": pd.Series(in_conflict, index=df.index).groupby(df["day"], observed=False).sum(),
    "rows_with_NaN": pd.Series(row_nan, index=df.index).groupby(df["day"], observed=False).sum(),
    "rows_with_Inf": pd.Series(row_inf, index=df.index).groupby(df["day"], observed=False).sum(),
    "rows_with_negative": pd.Series(row_neg, index=df.index).groupby(df["day"], observed=False).sum()})
per_day.loc["Total"] = per_day.sum()
display(per_day)
audit.to_csv(f"{OUT_DIR}/task1_audit_table.csv", index=False); per_day.to_csv(f"{OUT_DIR}/task1_audit_per_day.csv")
dup_by_label.to_csv(f"{OUT_DIR}/task1_audit_per_label.csv")
RESULTS["task1"] = {"rows": len(df), "features": len(FEATS), "attack_share": float(attack_share),
    "rows_without_label": n_label_nan, "exact_dup_rows": int(dup_exact.sum()),
    "conflict_vectors": int(len(conflict_vecs)), "conflict_rows": int(in_conflict.sum()),
    "nan_total": int(sum(nan_cnt.values())), "inf_total": int(sum(inf_cnt.values())),
    "neg_rows": int(row_neg.sum()), "neg_columns": [c for c in FEATS if neg_cnt[c] > 0],
    "constant_columns": constant_cols, "identical_groups": IDENT_GROUPS, "bad_labels": bad_labels,
    "monday_benign_only": bool((df.loc[df["day"] == "Mon", "Label"] == "BENIGN").all())}
del hl, feat_hash, dup_exact, in_conflict, row_nan, row_inf, row_neg; _ = gc.collect()

# %% [markdown]
# **Questions (Task 1)** — answered in the report, §III (Data), using the numbers above:
# 1. Which audit problem is the most dangerous for evaluation, and why?
# 2. Why does the dataset contain a benign-only day (Monday), and why is that day useful?

# %% [markdown]
# ## 2. Task 2 — Cleaning and leakage-free splits
# Order of operations (it matters): **(1) remove columns → (2) row-wise fixes → (3) remove duplicates → (4) split → (5) fit preprocessing on train only.**
#
# ### 2.1 Remove redundant columns and Destination Port
# * From every group of identical columns the first column is kept and the copies are dropped (this removes `Fwd Header Length.1`).
# * **Destination Port is dropped.** In this testbed several attacks always target one port (e.g. FTP-Patator → 21, SSH-Patator → 22,
#   web attacks → 80), so a model can learn *the port* instead of the *behaviour*; such a detector would not transfer to a network
#   where services run on other ports, and it would inflate the benchmark score.
# * Columns are removed **before** deduplication: rows that differed only in a dropped column become duplicates and are then removed.

# %%
dup_cols = [c for g in IDENT_GROUPS for c in g[1:]]
drop_cols = dup_cols + ([] if KEEP_DST_PORT else ["Destination Port"])
df = df.drop(columns=drop_cols)
FEATS = [c for c in df.columns if c not in ("Label", "day")]
print(f"dropped {len(drop_cols)} columns: {drop_cols}")
print(f"remaining features: {len(FEATS)}")

# %% [markdown]
# ### 2.2 Row-wise, data-independent fixes (done before deduplication)
# These steps use **no statistics of the data** (nothing is learned), so they cannot leak information. They are applied *before*
# deduplication because they can turn two different rows into identical rows; if they were applied after the split, such new
# duplicates could end up in different splits.
# * **Label repair:** the broken character in `Web Attack � Brute Force` etc. is replaced by ` - `.
# * **Rows without a label** (if any) are removed.
# * **Infinity → NaN:** infinite rates are treated as missing values and imputed later (fitted on train).
# * **Negative values:** `Init_Win_bytes_forward/backward = -1` means "window not observed", so a binary flag column is added for it;
#   then every negative value is clipped at 0, because counts, lengths, times and rates cannot be negative.

# %%
def repair_label(s):
    return re.sub(r"\s*[^\x00-\x7F]+\s*", " - ", s) if isinstance(s, str) else s
label_map = {l: repair_label(l) for l in df["Label"].dropna().unique()}
df["Label"] = df["Label"].map(label_map)
print("repaired labels:", {k: v for k, v in label_map.items() if k != v})
n_before = len(df); df = df[df["Label"].notna()]; print("rows without label removed:", n_before - len(df))

n_inf_fixed = 0
for c in FEATS:
    a = df[c].to_numpy(copy=True); m = np.isinf(a)
    if m.any(): n_inf_fixed += int(m.sum()); a[m] = np.nan; df[c] = a
FLAG_COLS = {}
for c in ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]:
    if c in df.columns:
        FLAG_COLS[c + "_missing"] = int((df[c] == -1).sum())
        df[c + "_missing"] = (df[c] == -1).astype(np.float32)
n_neg_fixed = 0
for c in FEATS:
    a = df[c].to_numpy(copy=True); m = a < 0
    if m.any(): n_neg_fixed += int(m.sum()); a[m] = 0; df[c] = a
FEATS = [c for c in df.columns if c not in ("Label", "day")]
print(f"Infinity -> NaN: {n_inf_fixed:,} values | negative values clipped to 0: {n_neg_fixed:,}")
print("flag columns added (rows with -1):", FLAG_COLS, "| features now:", len(FEATS))

# %% [markdown]
# ### 2.3 Remove duplicates before splitting
# 1. Exact duplicates (same features + same label): keep the first occurrence.
# 2. **Conflicting duplicates** (same features, different labels): **all rows of such a vector are dropped**. The true label cannot
#    be decided from the features (Engelen et al., 2021 document mislabelled flows), and keeping one label arbitrarily would inject
#    label noise. They are a small fraction of the data (see counts below).
#
# After this step every feature vector occurs exactly once, so no vector can appear in two splits.

# %%
rows_raw = len(df)
h = pd.util.hash_pandas_object(df[FEATS], index=False).to_numpy()
hl = pd.DataFrame({"h": h, "label": df["Label"].to_numpy()}, index=df.index)
exact = hl.duplicated(subset=["h", "label"])
hl = hl[~exact]
nl = hl.groupby("h")["label"].nunique()
conflict = hl["h"].isin(nl.index[nl > 1])
keep_idx = hl.index[~conflict]
dedup_stats = pd.DataFrame({
    "rows_before": df["Label"].value_counts(),
    "exact_dups_removed": df.loc[exact[exact].index, "Label"].value_counts(),
    "conflict_rows_removed": hl.loc[conflict, "label"].value_counts()}).fillna(0).astype(int)
df = df.loc[keep_idx]
dedup_stats["rows_after"] = df["Label"].value_counts().reindex(dedup_stats.index).fillna(0).astype(int)
dedup_stats.loc["Total"] = dedup_stats.sum()
print(f"rows before dedup: {rows_raw:,} | exact duplicates removed: {int(exact.sum()):,} | "
      f"conflicting rows removed: {int(conflict.sum()):,} | rows after: {len(df):,}")
display(dedup_stats.sort_values("rows_before", ascending=False))
assert not pd.util.hash_pandas_object(df[FEATS], index=False).duplicated().any()
RESULTS["task2"] = {"dropped_columns": drop_cols, "n_features": len(FEATS), "flag_columns": FLAG_COLS,
    "rows_before_dedup": rows_raw, "exact_dups_removed": int(exact.sum()), "conflict_rows_removed": int(conflict.sum()),
    "rows_after_dedup": len(df), "inf_to_nan": n_inf_fixed, "neg_clipped": n_neg_fixed, "label_repair": label_map}
del h, hl, exact, nl, conflict; _ = gc.collect()

# %% [markdown]
# ### 2.4 Split 70 / 15 / 15, stratified, fixed seed
# Stratification uses the **original attack label** (not only the binary label) so that rare families such as Heartbleed,
# SQL Injection and Infiltration are present in every split.

# %%
y_all = (df["Label"] != "BENIGN").astype(np.int8)
idx_train, idx_tmp = train_test_split(df.index.to_numpy(), test_size=0.30, random_state=SEED, stratify=df["Label"])
idx_val, idx_test = train_test_split(idx_tmp, test_size=0.50, random_state=SEED, stratify=df.loc[idx_tmp, "Label"])
SPLITS = {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}
split_sizes = pd.DataFrame({s: {"rows": len(i), "share_%": round(100 * len(i) / len(df), 2),
                                "benign (0)": int((y_all.loc[i] == 0).sum()), "attack (1)": int((y_all.loc[i] == 1).sum())}
                            for s, i in SPLITS.items()}).T
display(split_sizes)
label_per_split = pd.DataFrame({s: df.loc[i, "Label"].value_counts() for s, i in SPLITS.items()}).fillna(0).astype(int)
display(label_per_split.sort_values("train", ascending=False))
RESULTS["task2"]["split_sizes"] = split_sizes.to_dict(orient="index")
RESULTS["task2"]["label_per_split"] = label_per_split.to_dict(orient="index")

# %% [markdown]
# ### 2.5 Preprocessing pipeline — fitted on the training set only
# | Step | Learns from data? | What it learns |
# |---|---|---|
# | `SimpleImputer(median)` | **yes** | median of every column (train) |
# | `VarianceThreshold(0)` | **yes** | which columns are constant (train) |
# | `log1p` | no | fixed function (features are heavy-tailed and ≥ 0) |
# | `StandardScaler` | **yes** | mean and standard deviation (train) |
#
# No feature selection by label is used. The same fitted pipeline transforms validation and test.

# %%
prep = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("drop_constant", VarianceThreshold(threshold=0.0)),
    ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
    ("scale", StandardScaler()),
])
t0 = time.perf_counter()
prep.fit(df.loc[SPLITS["train"], FEATS])                                  # fit on TRAIN only
X_train = prep.transform(df.loc[SPLITS["train"], FEATS]).astype(np.float32)  # transform train
X_val = prep.transform(df.loc[SPLITS["val"], FEATS]).astype(np.float32)      # transform validation
X_test = prep.transform(df.loc[SPLITS["test"], FEATS]).astype(np.float32)    # transform test
y_train, y_val, y_test = (y_all.loc[SPLITS[s]].to_numpy() for s in ("train", "val", "test"))
MODEL_FEATS = list(prep.get_feature_names_out(FEATS))
print(f"pipeline fitted on train in {time.perf_counter()-t0:.1f} s")
print("constant columns removed by VarianceThreshold (fitted on train):", sorted(set(FEATS) - set(MODEL_FEATS)))
print(f"model input: {len(MODEL_FEATS)} features | X_train {X_train.shape} | X_val {X_val.shape} | X_test {X_test.shape}")
print("train mean/std after scaling (should be ~0/~1):", X_train.mean().round(4), X_train.std().round(4))
RESULTS["task2"]["model_features"] = MODEL_FEATS

# %% [markdown]
# ### 2.6 Proof that the splits are independent
# Every cleaned feature vector is hashed; the hash sets of the three splits must not intersect.

# %%
split_hash = {s: set(pd.util.hash_pandas_object(df.loc[i, FEATS], index=False).to_numpy()) for s, i in SPLITS.items()}
overlap = pd.DataFrame([
    ("train ∩ val", len(split_hash["train"] & split_hash["val"])),
    ("train ∩ test", len(split_hash["train"] & split_hash["test"])),
    ("val ∩ test", len(split_hash["val"] & split_hash["test"]))], columns=["pair", "shared feature vectors"])
display(overlap)
print("unique hashes per split:", {s: len(v) for s, v in split_hash.items()})
assert overlap["shared feature vectors"].sum() == 0, "LEAKAGE: a feature vector appears in more than one split"
RESULTS["task2"]["overlap"] = dict(zip(overlap["pair"], overlap["shared feature vectors"].astype(int)))
del split_hash; _ = gc.collect()

# %% [markdown]
# ### 2.7 Split manifest
# `artifacts/split_manifest.csv.gz` lists, for every kept row, its `row_id` (position in the raw concatenation of the 8 files in
# alphabetical order, as produced by `load_raw()`), the split, the day and the original label. With it anyone can rebuild the same splits.

# %%
manifest = pd.concat([pd.DataFrame({"row_id": i, "split": s}) for s, i in SPLITS.items()]).sort_values("row_id")
manifest["day"] = df.loc[manifest["row_id"], "day"].to_numpy()
manifest["label"] = df.loc[manifest["row_id"], "Label"].to_numpy()
manifest.to_csv(f"{OUT_DIR}/split_manifest.csv.gz", index=False, compression="gzip")
print(f"saved {len(manifest):,} rows to {OUT_DIR}/split_manifest.csv.gz")
display(manifest.head())
# keep the unscaled test features and the metadata for error analysis; free the rest
test_raw = df.loc[SPLITS["test"], FEATS + ["Label", "day"]].copy()
val_labels = df.loc[SPLITS["val"], "Label"].to_numpy()
del df, manifest, y_all; _ = gc.collect()

# %% [markdown]
# **Questions (Task 2)** — answered in the report, §IV (Method): why duplicates are removed before the split; why column removal
# comes before deduplication (and what happens if Destination Port is dropped after deduplicating); which steps learn from data.

# %% [markdown]
# ## 3. Task 3 — Classical baselines
# Both baselines use **exactly the same splits and preprocessed features** as the MLP. Hyper-parameters are chosen by
# **validation PR-AUC** (average precision). The search runs on a stratified subsample of the training set
# (`TUNE_N` rows) for speed; the **final models are trained on the full training set**.

# %%
def pr_auc(y, s): return float(average_precision_score(y, s))
rng = np.random.default_rng(SEED)
tune_idx, _ = train_test_split(np.arange(len(y_train)), train_size=min(TUNE_N, len(y_train) - 1),
                               random_state=SEED, stratify=y_train)
Xt_tune, yt_tune = X_train[tune_idx], y_train[tune_idx]
print(f"tuning subsample: {len(tune_idx):,} rows ({100*yt_tune.mean():.2f} % attack); validation: {len(y_val):,} rows")

lr_grid = [{"C": C} for C in [0.001, 0.01, 0.1, 1.0, 10.0]]
lr_rows = []
for p in lr_grid:
    t0 = time.perf_counter()
    m = LogisticRegression(C=p["C"], class_weight="balanced", max_iter=1000, random_state=SEED).fit(Xt_tune, yt_tune)
    lr_rows.append({**p, "val_PR_AUC": pr_auc(y_val, m.predict_proba(X_val)[:, 1]), "fit_s": time.perf_counter() - t0})
lr_search = pd.DataFrame(lr_rows); display(lr_search.round(5))

hgb_grid = [{"learning_rate": lr_, "max_leaf_nodes": ml, "class_weight": cw}
            for lr_ in [0.05, 0.1] for ml in [31, 127] for cw in [None, "balanced"]]
hgb_rows = []
for p in hgb_grid:
    t0 = time.perf_counter()
    m = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=SEED, **p).fit(Xt_tune, yt_tune)
    hgb_rows.append({**p, "val_PR_AUC": pr_auc(y_val, m.predict_proba(X_val)[:, 1]), "fit_s": time.perf_counter() - t0})
hgb_search = pd.DataFrame(hgb_rows); display(hgb_search.round(5))
lr_search.to_csv(f"{OUT_DIR}/task3_lr_search.csv", index=False); hgb_search.to_csv(f"{OUT_DIR}/task3_hgb_search.csv", index=False)
best_lr = lr_grid[int(lr_search["val_PR_AUC"].idxmax())]; best_hgb = hgb_grid[int(hgb_search["val_PR_AUC"].idxmax())]
print("best LR:", best_lr, "| best HGB:", best_hgb)
del Xt_tune, yt_tune; _ = gc.collect()

# %% [markdown]
# ### 3.1 Final baselines on the full training set

# %%
def time_inference_per_10k(predict_fn, X, n=100_000, repeats=3):
    Xs = X[:min(n, len(X))]; best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter(); predict_fn(Xs); best = min(best, time.perf_counter() - t0)
    return best / len(Xs) * 10_000

MODELS = {}
t0 = time.perf_counter()
lr_model = LogisticRegression(C=best_lr["C"], class_weight="balanced", max_iter=1000, random_state=SEED).fit(X_train, y_train)
lr_time = time.perf_counter() - t0
t0 = time.perf_counter()
hgb_model = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=SEED, **best_hgb).fit(X_train, y_train)
hgb_time = time.perf_counter() - t0
for name, m, tt, hp in [("Logistic Regression", lr_model, lr_time, best_lr), ("HistGradientBoosting", hgb_model, hgb_time, best_hgb)]:
    s_val = m.predict_proba(X_val)[:, 1]
    MODELS[name] = {"val_scores": s_val, "train_time_s": tt, "hparams": hp,
                    "infer_ms_per_10k": 1000 * time_inference_per_10k(lambda X: m.predict_proba(X), X_val),
                    "predict": (lambda mm: (lambda X: mm.predict_proba(X)[:, 1]))(m)}
    print(f"{name:22s} trained on {len(y_train):,} rows in {tt:7.1f} s | val PR-AUC = {pr_auc(y_val, s_val):.4f}")
RESULTS["task3"] = {"lr_search": lr_rows, "hgb_search": hgb_rows, "best_lr": best_lr, "best_hgb": best_hgb,
                    "lr_train_s": lr_time, "hgb_train_s": hgb_time}

# %% [markdown]
# ## 4. Task 4 — MLP in PyTorch
# * Architecture: `Linear(d,256) → ReLU → Dropout(0.2) → Linear(256,128) → ReLU → Dropout(0.2) → Linear(128,1)` (one logit).
# * Class imbalance: `BCEWithLogitsLoss(pos_weight = n_benign / n_attack)` computed **from the training labels**. Unlike a weighted
#   sampler it uses every benign flow in every epoch (no information thrown away, no repeated attack rows), and it is one number to explain.
# * Adam with weight decay; own training loop; early stopping on **validation PR-AUC** (patience 5); the best checkpoint is restored.
# * The final configuration is trained with three seeds.

# %%
class MLP(nn.Module):
    def __init__(self, d_in, hidden=(256, 128), dropout=0.2):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))          # raw logit; sigmoid only at inference
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

MLP_CFG = {"hidden": (256, 128), "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-5,
           "batch_size": 1024, "max_epochs": int(os.environ.get("MLP_MAX_EPOCHS", 30)), "patience": 5}
n_pos, n_neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
POS_WEIGHT = n_neg / n_pos
print(f"training labels: {n_neg:,} benign / {n_pos:,} attack -> pos_weight = {POS_WEIGHT:.3f}")
Xtr_t, ytr_t = torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32)).reshape(-1, 1)
Xva_t, yva_t = torch.from_numpy(X_val), torch.from_numpy(y_val.astype(np.float32)).reshape(-1, 1)
print(MLP(X_train.shape[1], MLP_CFG["hidden"], MLP_CFG["dropout"]))

# %%
@torch.no_grad()
def predict_logits(model, X, bs=65536):
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])

def train_mlp(seed, cfg=MLP_CFG):
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = MLP(Xtr_t.shape[1], cfg["hidden"], cfg["dropout"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_WEIGHT]))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_ap, best_state, best_epoch, wait, hist = -1.0, None, 0, 0, []
    t_start = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train(); run_loss = 0.0
        for idx in torch.randperm(len(Xtr_t), generator=gen).split(cfg["batch_size"]):  # shuffled mini-batches
            xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad()                       # clear accumulated gradients
            loss = loss_fn(model(xb), yb)         # forward pass on logits
            loss.backward()                       # backpropagation
            opt.step()                            # Adam update
            run_loss += loss.item() * len(idx)
        val_logits = predict_logits(model, Xva_t)  # model.eval() inside: dropout off
        val_loss = loss_fn(val_logits, yva_t).item()
        val_ap = pr_auc(y_val, torch.sigmoid(val_logits).numpy().ravel())
        hist.append({"epoch": epoch, "train_loss": run_loss / len(Xtr_t), "val_loss": val_loss, "val_PR_AUC": val_ap})
        if val_ap > best_ap + 1e-5:                # early stopping on VALIDATION PR-AUC
            best_ap, best_epoch, wait = val_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        print(f"  seed {seed} | epoch {epoch:2d} | train loss {hist[-1]['train_loss']:.4f} | "
              f"val loss {val_loss:.4f} | val PR-AUC {val_ap:.5f}{'  *' if best_epoch == epoch else ''}")
        if wait >= cfg["patience"]:
            break
    train_time = time.perf_counter() - t_start
    model.load_state_dict(best_state)              # restore best checkpoint
    return model, pd.DataFrame(hist), {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(hist),
                                       "best_val_PR_AUC": best_ap, "train_time_s": train_time}

# %%
mlp_models, mlp_hists, mlp_runs = {}, {}, []
for s in MLP_SEEDS:
    print(f"=== MLP seed {s} ===")
    m, hist, info = train_mlp(s)
    mlp_models[s], mlp_hists[s] = m, hist
    mlp_runs.append(info)
    torch.save(m.state_dict(), f"{OUT_DIR}/mlp_seed{s}.pt")
mlp_runs = pd.DataFrame(mlp_runs)
display(mlp_runs)
print(f"validation PR-AUC over {len(MLP_SEEDS)} seeds: mean = {mlp_runs['best_val_PR_AUC'].mean():.5f}, "
      f"std = {mlp_runs['best_val_PR_AUC'].std(ddof=1):.5f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for s in MLP_SEEDS:
    h = mlp_hists[s]
    axes[0].plot(h["epoch"], h["train_loss"], marker="o", ms=3, label=f"seed {s}")
    axes[1].plot(h["epoch"], h["val_loss"], marker="o", ms=3, label=f"seed {s}")
    axes[2].plot(h["epoch"], h["val_PR_AUC"], marker="o", ms=3, label=f"seed {s}")
for ax, t, yl in zip(axes, ["Training loss", "Validation loss", "Validation PR-AUC"],
                     ["Weighted BCE loss (unitless)", "Weighted BCE loss (unitless)", "PR-AUC (unitless)"]):
    ax.set_title(t); ax.set_xlabel("Epoch (number of passes over training set)"); ax.set_ylabel(yl); ax.grid(alpha=.3); ax.legend()
fig.suptitle("Fig. 2. MLP learning curves (best checkpoint = highest validation PR-AUC)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig2_mlp_learning_curves.png", dpi=150); plt.show()

# %%
n_params = sum(p.numel() for p in mlp_models[MLP_SEEDS[0]].parameters())
mlp_infer = 1000 * np.mean([time_inference_per_10k(lambda X, mm=mm: predict_logits(mm, torch.from_numpy(X)), X_val)
                            for mm in mlp_models.values()])
print(f"trainable parameters: {n_params:,}")
print(f"training time per run: mean {mlp_runs['train_time_s'].mean():.1f} s, std {mlp_runs['train_time_s'].std(ddof=1):.1f} s "
      f"(total {mlp_runs['train_time_s'].sum():.1f} s for {len(MLP_SEEDS)} seeds)")
print(f"inference time: {mlp_infer:.2f} ms per 10,000 flows on {ENV['cpu']} ({ENV['torch_threads']} threads)")
for s, mm in mlp_models.items():
    MODELS[f"MLP (seed {s})"] = {"val_scores": torch.sigmoid(predict_logits(mm, Xva_t)).numpy().ravel(),
        "train_time_s": float(mlp_runs.set_index("seed").loc[s, "train_time_s"]), "hparams": MLP_CFG,
        "infer_ms_per_10k": mlp_infer,
        "predict": (lambda m_: (lambda X: torch.sigmoid(predict_logits(m_, torch.from_numpy(X))).numpy().ravel()))(mm)}
RESULTS["task4"] = {"cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in MLP_CFG.items()},
    "pos_weight": POS_WEIGHT, "n_params": n_params, "runs": mlp_runs.to_dict(orient="records"),
    "val_PR_AUC_mean": float(mlp_runs["best_val_PR_AUC"].mean()), "val_PR_AUC_std": float(mlp_runs["best_val_PR_AUC"].std(ddof=1)),
    "infer_ms_per_10k": mlp_infer, "history": {s: h.to_dict(orient="list") for s, h in mlp_hists.items()}}

# %% [markdown]
# ## 5. Task 5 — Evaluation, comparison and error analysis
# ### 5.1 Thresholds chosen on validation (rule fixed in advance)
# **Rule: the threshold that maximises F1 on the validation set.** It is then applied unchanged to the test set.
# The "best model" for the confusion matrix is also fixed **before** the test set is opened: the model with the highest validation PR-AUC.

# %%
def max_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.nanargmax(f1)); return float(t[i]), float(f1[i])

def metrics_at(y, s, thr):
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    return {"PR_AUC": pr_auc(y, s), "ROC_AUC": float(roc_auc_score(y, s)),
            "F1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "precision": prec, "recall": rec,
            "FPR": fp / (fp + tn), "accuracy": (tp + tn) / len(y), "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}

thr_rows = []
for name, M in MODELS.items():
    M["threshold"], f1v = max_f1_threshold(y_val, M["val_scores"])
    thr_rows.append({"model": name, "threshold": M["threshold"], "val_F1_at_thr": f1v, "val_PR_AUC": pr_auc(y_val, M["val_scores"])})
thr_table = pd.DataFrame(thr_rows); display(thr_table.round(5))
BEST = thr_table.loc[thr_table["val_PR_AUC"].idxmax(), "model"]
print("best model by VALIDATION PR-AUC (fixed before testing):", BEST)

# %% [markdown]
# ### 5.2 Single evaluation on the untouched test set
# This is the **only** cell that uses `X_test` / `y_test` for scoring.

# %%
TEST_SCORES, rows = {}, []
for name, M in MODELS.items():
    TEST_SCORES[name] = M["predict"](X_test)
    rows.append({"model": name, **metrics_at(y_test, TEST_SCORES[name], M["threshold"]),
                 "train_time_s": M["train_time_s"], "infer_ms_per_10k": M["infer_ms_per_10k"]})
per_model = pd.DataFrame(rows).set_index("model")
mlp_rows = per_model.loc[[f"MLP (seed {s})" for s in MLP_SEEDS]]
cols = ["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC", "accuracy", "train_time_s", "infer_ms_per_10k"]
comparison = per_model.loc[["Logistic Regression", "HistGradientBoosting"], cols].copy()
comparison.loc["MLP (mean of 3 seeds)"] = mlp_rows[cols].mean()
comparison.loc["MLP (std of 3 seeds)"] = mlp_rows[cols].std(ddof=1)
comparison["false_alarms_per_1M_benign"] = comparison["FPR"] * 1_000_000
display(per_model[cols + ["TP", "FP", "FN", "TN"]].round(5))
display(comparison.round(5))
comparison.to_csv(f"{OUT_DIR}/task5_test_comparison.csv"); per_model.to_csv(f"{OUT_DIR}/task5_test_per_model.csv")
RESULTS["task5"] = {"threshold_rule": "max F1 on validation", "thresholds": thr_table.to_dict(orient="records"),
                    "best_model_by_val": BEST, "test_per_model": per_model.to_dict(orient="index"),
                    "test_comparison": comparison.to_dict(orient="index")}

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for name in ["Logistic Regression", "HistGradientBoosting", f"MLP (seed {MLP_SEEDS[0]})"]:
    p, r, _ = precision_recall_curve(y_test, TEST_SCORES[name])
    axes[0].plot(r, p, label=f"{name} (AP = {pr_auc(y_test, TEST_SCORES[name]):.4f})")
axes[0].set_xlabel("Recall (fraction of attacks detected)"); axes[0].set_ylabel("Precision (fraction of alerts that are attacks)")
axes[0].set_title("Fig. 3a. Precision–recall curves (test set)"); axes[0].grid(alpha=.3); axes[0].legend(loc="lower left")
axes[0].set_ylim(0, 1.02)
y_pred_best = (TEST_SCORES[BEST] >= MODELS[BEST]["threshold"]).astype(int)
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_best), display_labels=["Benign (0)", "Attack (1)"]).plot(
    ax=axes[1], values_format=",d", colorbar=False, cmap="Blues")
axes[1].set_title(f"Fig. 3b. Confusion matrix (test), {BEST}, thr = {MODELS[BEST]['threshold']:.3f}")
axes[1].set_xlabel("Predicted class (number of flows)"); axes[1].set_ylabel("True class (number of flows)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig3_pr_curves_confusion.png", dpi=150); plt.show()

# %% [markdown]
# ### 5.3 Recall per attack label (best model), with test counts
# Labels with very few test examples (Heartbleed, SQL Injection, Infiltration) are reported as counts only; no conclusions are drawn from them.

# %%
tr = test_raw.assign(score=TEST_SCORES[BEST], pred=y_pred_best, y=y_test)
per_label = tr.groupby("Label").agg(test_examples=("y", "size"), detected=("pred", "sum"))
per_label["recall"] = per_label["detected"] / per_label["test_examples"]
per_label.loc["BENIGN", "recall"] = np.nan                       # for benign 'detected' = false positives
per_label.loc["BENIGN", "detected"] = int(((tr["Label"] == "BENIGN") & (tr["pred"] == 1)).sum())
per_label["detected / total"] = per_label["detected"].astype(int).astype(str) + " / " + per_label["test_examples"].astype(str)
per_label["note"] = np.where(per_label["test_examples"] < 50, "few examples: count only", "")
per_label = per_label.sort_values("test_examples", ascending=False)
display(per_label)
for name in MODELS:  # per-label recall for every model (for the discussion)
    pr_ = (TEST_SCORES[name] >= MODELS[name]["threshold"]).astype(int)
    per_label[f"recall {name}"] = pd.Series(pr_, index=tr.index).groupby(tr["Label"]).mean()
per_label.to_csv(f"{OUT_DIR}/task5_recall_per_label.csv")
RESULTS["task5"]["per_label"] = per_label.drop(columns=["note"]).to_dict(orient="index")

# %% [markdown]
# ### 5.4 Error analysis: misclassified flows

# %%
SHOW = ["Label", "day", "score", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
        "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Bytes/s", "Flow IAT Mean",
        "Init_Win_bytes_forward", "Init_Win_bytes_backward", "PSH Flag Count", "ACK Flag Count"]
SHOW = [c for c in SHOW if c in tr.columns]
fn_rows, fp_rows = tr[(tr["y"] == 1) & (tr["pred"] == 0)], tr[(tr["y"] == 0) & (tr["pred"] == 1)]
print(f"{BEST}: false negatives = {len(fn_rows):,}, false positives = {len(fp_rows):,}")
print("false negatives per attack label:"); display(fn_rows["Label"].value_counts().to_frame("missed"))
print("false positives per day:"); display(fp_rows["day"].value_counts().to_frame("false alarms"))
print("10 false negatives (missed attacks):")
display(fn_rows.sample(min(10, len(fn_rows)), random_state=SEED)[SHOW])
print("10 false positives (false alarms):")
display(fp_rows.sample(min(10, len(fp_rows)), random_state=SEED)[SHOW])
if len(fn_rows):
    top = fn_rows["Label"].value_counts().index[0]
    cmp_ = pd.DataFrame({f"{top}: missed (median)": fn_rows.loc[fn_rows["Label"] == top, SHOW[3:]].median(),
                         f"{top}: detected (median)": tr.loc[(tr["Label"] == top) & (tr["pred"] == 1), SHOW[3:]].median(),
                         "BENIGN (median)": tr.loc[tr["Label"] == "BENIGN", SHOW[3:]].median()})
    print(f"Most-missed family: {top}. Median feature values, missed vs detected vs benign:"); display(cmp_)
    cmp_.to_csv(f"{OUT_DIR}/task5_error_analysis_median.csv")
pd.concat([fn_rows.sample(min(10, len(fn_rows)), random_state=SEED)[SHOW].assign(error="FN"),
           fp_rows.sample(min(10, len(fp_rows)), random_state=SEED)[SHOW].assign(error="FP")]).to_csv(
    f"{OUT_DIR}/task5_misclassified_examples.csv")
RESULTS["task5"]["fn_per_label"] = fn_rows["Label"].value_counts().to_dict()
RESULTS["task5"]["fp_per_day"] = {str(k): int(v) for k, v in fp_rows["day"].value_counts().items()}

# %% [markdown]
# **Questions (Task 5)** — answered in the report, §V (Results): why PR-AUC and not accuracy; how many false alarms per day at
# 1 million flows per day (column `false_alarms_per_1M_benign`); whether the vendor's 99.9 % accuracy claim is meaningful.

# %% [markdown]
# ## 6. Save all results
# Task 6 (leakage experiment) is in the second notebook `DLC_A1_task6_leakage.ipynb`: it reloads the raw data in a fresh
# kernel, which keeps the memory use within 8 GB of RAM.

# %%
def to_jsonable(o):
    if isinstance(o, dict): return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o): return None
    return o
with open(f"{OUT_DIR}/results.json", "w") as f:
    json.dump(to_jsonable(RESULTS), f, indent=2)
print("saved", f"{OUT_DIR}/results.json"); print("figures:", sorted(os.listdir(FIG_DIR)))
