"""Generate report/numbers.tex and report/tables/*.tex from the notebook outputs (artifacts/).
Every number in the report comes from here, so the report always matches the notebook.
Run from the repository root:  python report/gen_numbers.py
"""
import json, os
import numpy as np
import pandas as pd

A, R = "artifacts", "report"
os.makedirs(f"{R}/tables", exist_ok=True)
res = json.load(open(f"{A}/results.json"))
t1, t2, t3, t4, t5 = (res[k] for k in ("task1", "task2", "task3", "task4", "task5"))
t6 = res.get("task6")

def n(x): return f"{int(round(x)):,}".replace(",", "{,}")
def f(x, d=4): return f"{x:.{d}f}"
def pc(x, d=2): return f"{100*x:.{d}f}\\,\\%"

M = {}
M["RowsRaw"] = n(t1["rows"]); M["FeatRaw"] = str(t1["features"]); M["AttackShare"] = pc(t1["attack_share"])
M["DupRows"] = n(t1["exact_dup_rows"]); M["DupShare"] = pc(t1["exact_dup_rows"] / t1["rows"], 1)
M["ConflictVecs"] = n(t1["conflict_vectors"]); M["ConflictRows"] = n(t1["conflict_rows"])
M["NanTotal"] = n(t1["nan_total"]); M["InfTotal"] = n(t1["inf_total"]); M["NegRows"] = n(t1["neg_rows"])
M["NegCols"] = str(len(t1["neg_columns"])); M["ConstCols"] = str(len(t1["constant_columns"]))
M["IdentGroups"] = str(len(t1["identical_groups"])); M["IdentExtra"] = str(sum(len(g) - 1 for g in t1["identical_groups"]))
per_day = pd.read_csv(f"{A}/task1_audit_per_day.csv", index_col=0)
M["MonRows"] = n(per_day.loc["Mon", "rows"])
M["DroppedCols"] = str(len(t2["dropped_columns"])); M["FeatClean"] = str(t2["n_features"])
M["FeatModel"] = str(len(t2["model_features"]))
M["DedupRemoved"] = n(t2["exact_dups_removed"]); M["ConflictRemoved"] = n(t2["conflict_rows_removed"])
M["RowsClean"] = n(t2["rows_after_dedup"]); M["RowsRemovedShare"] = pc(1 - t2["rows_after_dedup"] / t2["rows_before_dedup"], 1)
M["ExtraDupsFromCols"] = n(t2["exact_dups_removed"] - t1["exact_dup_rows"])
M["InfToNan"] = n(t2["inf_to_nan"]); M["NegClipped"] = n(t2["neg_clipped"])
ss = t2["split_sizes"]
for s, k in [("train", "Train"), ("val", "Val"), ("test", "Test")]:
    M[f"N{k}"] = n(ss[s]["rows"]); M[f"N{k}Att"] = n(ss[s]["attack (1)"]); M[f"N{k}Ben"] = n(ss[s]["benign (0)"])
M["TestAttShare"] = pc(ss["test"]["attack (1)"] / ss["test"]["rows"], 1)
M["MajorityAcc"] = pc(ss["test"]["benign (0)"] / ss["test"]["rows"], 1)
lps = t2["label_per_split"]
before = pd.read_csv(f"{A}/task1_audit_per_label.csv", index_col=0)["rows"]
M["PortScanRaw"] = n(before.filter(like="PortScan").iloc[0])
M["PortScanClean"] = n(sum(lps["PortScan"].values()))
M["PortScanUniqueTest"] = n(lps["PortScan"]["test"])

lr_s, hgb_s = pd.DataFrame(t3["lr_search"]), pd.DataFrame(t3["hgb_search"])
M["LRBestC"] = f"{t3['best_lr']['C']:g}"; M["LRBestVal"] = f(lr_s["val_PR_AUC"].max())
b = t3["best_hgb"]; M["HGBBestLR"] = f"{b['learning_rate']:g}"; M["HGBBestLeaves"] = str(b["max_leaf_nodes"])
M["HGBBestCW"] = "balanced" if b["class_weight"] == "balanced" else "none"; M["HGBBestVal"] = f(hgb_s["val_PR_AUC"].max(), 5)
M["HGBValRange"] = f(hgb_s["val_PR_AUC"].max() - hgb_s["val_PR_AUC"].min(), 5)
M["LRTrain"] = f"{t3['lr_train_s']:.0f}"; M["HGBTrain"] = f"{t3['hgb_train_s']:.0f}"

runs = pd.DataFrame(t4["runs"])
M["PosWeight"] = f"{t4['pos_weight']:.2f}"; M["NParams"] = n(t4["n_params"])
M["MLPValMean"] = f(t4["val_PR_AUC_mean"], 5); M["MLPValStd"] = f(t4["val_PR_AUC_std"], 5)
M["MLPTrainMean"] = f"{runs['train_time_s'].mean():.0f}"; M["MLPTrainStd"] = f"{runs['train_time_s'].std(ddof=1):.0f}"
M["MLPEpochsMin"] = str(runs["epochs_run"].min()); M["MLPEpochsMax"] = str(runs["epochs_run"].max())
M["MLPBestEpochs"] = ", ".join(str(e) for e in runs["best_epoch"])
M["MLPInfer"] = f"{t4['infer_ms_per_10k']:.1f}"

cmp_ = pd.DataFrame(t5["test_comparison"]).T
pm = pd.DataFrame(t5["test_per_model"]).T
M["BestModel"] = t5["best_model_by_val"]
for key, row in [("LR", "Logistic Regression"), ("HGB", "HistGradientBoosting"), ("MLP", "MLP (mean of 3 seeds)")]:
    r = cmp_.loc[row]
    M[f"{key}PRAUC"] = f(r["PR_AUC"]); M[f"{key}FOne"] = f(r["F1"]); M[f"{key}Prec"] = f(r["precision"])
    M[f"{key}Rec"] = f(r["recall"]); M[f"{key}FPR"] = pc(r["FPR"], 3); M[f"{key}Acc"] = pc(r["accuracy"], 2)
    M[f"{key}Alarms"] = n(r["false_alarms_per_1M_benign"]); M[f"{key}Infer"] = f"{r['infer_ms_per_10k']:.1f}"
    M[f"{key}TrainT"] = f"{r['train_time_s']:.0f}"
sd = cmp_.loc["MLP (std of 3 seeds)"]
M["MLPPRAUCStd"] = f(sd["PR_AUC"], 5); M["MLPFOneStd"] = f(sd["F1"], 4); M["MLPFPRStd"] = pc(sd["FPR"], 3)
M["MLPAlarmsStd"] = n(sd["false_alarms_per_1M_benign"])
mlp_pm = pm.loc[[i for i in pm.index if i.startswith("MLP")]]
M["MLPAlarmsMin"] = n(mlp_pm["FPR"].min() * 1e6); M["MLPAlarmsMax"] = n(mlp_pm["FPR"].max() * 1e6)
best = pm.loc[M["BestModel"]]
M["BestTP"], M["BestFP"], M["BestFN"], M["BestTN"] = (n(best[k]) for k in ("TP", "FP", "FN", "TN"))
pl = pd.read_csv(f"{A}/task5_recall_per_label.csv", index_col=0)
M["BotRecallBest"] = f(pl.loc["Bot", "recall"], 2); M["BotDet"] = pl.loc["Bot", "detected / total"]
M["BotRecallHGB"] = f(pl.loc["Bot", "recall HistGradientBoosting"], 2)
M["SSHRecallBest"] = f(pl.loc["SSH-Patator", "recall"], 2); M["SSHRecallHGB"] = f(pl.loc["SSH-Patator", "recall HistGradientBoosting"], 2)
M["SSHRecallLR"] = f(pl.loc["SSH-Patator", "recall Logistic Regression"], 2)
fnl = t5["fn_per_label"]; M["NFN"] = n(sum(fnl.values())); top = max(fnl, key=fnl.get)
M["TopMissed"] = top; M["TopMissedN"] = n(fnl[top])
M["HulkRecallBest"] = f(pl.loc["DoS Hulk", "recall"], 4)
med = pd.read_csv(f"{A}/task5_error_analysis_median.csv", index_col=0)
M["MedFwdBytesMissed"] = n(med.iloc[:, 0]["Total Length of Fwd Packets"]); M["MedFwdPktMissed"] = n(med.iloc[:, 0]["Total Fwd Packets"]); M["MedBwdPktMissed"] = n(med.iloc[:, 0]["Total Backward Packets"])
M["MedDurMissed"] = n(med.iloc[:, 0]["Flow Duration"]); M["MedDurDetected"] = n(med.iloc[:, 1]["Flow Duration"])

if t6:
    nv, cl = t6["naive"], t5["test_per_model"]["HistGradientBoosting"]
    M["NaiveTestRows"] = n(t6["naive_test_rows"]); M["NaiveCopies"] = n(t6["naive_test_rows_with_copy_in_train"])
    M["NaiveCopyShare"] = pc(t6["naive_test_rows_with_copy_in_train"] / t6["naive_test_rows"], 1)
    M["NaiveAttCopies"] = n(t6["naive_attack_rows_with_copy"])
    for k, nm in [("PR_AUC", "PRAUC"), ("F1", "FOne"), ("precision", "Prec"), ("recall", "Rec"), ("ROC_AUC", "ROC")]:
        M[f"Naive{nm}"] = f(nv[k]); M[f"Clean{nm}"] = f(cl[k])
    M["NaiveFPR"] = pc(nv["FPR"], 3); M["CleanFPR"] = pc(cl["FPR"], 3)
    M["NaiveAcc"] = pc(nv["accuracy"], 2); M["CleanAcc"] = pc(cl["accuracy"], 2)
    M["NaiveCopyRec"] = f(t6["naive_on_copies"]["recall"]); M["NaiveNoCopyRec"] = f(t6["naive_on_non_copies"]["recall"])
    M["NaiveCopyFPR"] = pc(t6["naive_on_copies"]["FPR"], 3); M["NaiveNoCopyFPR"] = pc(t6["naive_on_non_copies"]["FPR"], 3)
    M["NaiveCopyPRAUC"] = f(t6["naive_on_copies"]["PR_AUC"]); M["NaiveNoCopyPRAUC"] = f(t6["naive_on_non_copies"]["PR_AUC"])
    M["NaiveFP"] = n(nv["FP"]); M["CleanFP"] = n(cl["FP"])
    M["FPRRatio"] = f"{nv['FPR'] / cl['FPR']:.1f}"
    dc = t6["decomposition"]
    M["ConfTestRows"] = n(dc["rows of conflicting vectors"]["rows"]); M["ConfFP"] = n(dc["rows of conflicting vectors"]["FP"])
    M["ConfFN"] = n(dc["rows of conflicting vectors"]["FN"])
    M["ConfFPShare"] = pc(dc["rows of conflicting vectors"]["FP"] / nv["FP"], 0)
    wc = dc["without conflicting vectors"]
    M["NoConfPRAUC"] = f(wc["PR_AUC"]); M["NoConfFPR"] = pc(wc["FPR"], 3); M["NoConfRec"] = f(wc["recall"]); M["NoConfPrec"] = f(wc["precision"])
    M["NoConfFOne"] = f(wc["F1"])
    cpl = t6["copies_per_label"]
    M["PortScanCopyShare"] = f"{cpl['PortScan']['share_%']:.0f}\\,\\%"; M["SSHCopyShare"] = f"{cpl['SSH-Patator']['share_%']:.0f}\\,\\%"
    M["HulkCopyShare"] = f"{cpl['DoS Hulk']['share_%']:.0f}\\,\\%"
    with open(f"{R}/tables/decomp.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nNaive test subset & Rows & PR-AUC & Recall & Prec. & FPR (\\%)\\\\\n\\midrule\n")
        for k, lab in [("all naive test rows", "All"), ("rows WITH a copy in train", "With copy in train"),
                       ("rows WITHOUT a copy", "Without copy"), ("rows of conflicting vectors", "Conflicting vectors"),
                       ("without conflicting vectors", "Without conflicts"), ("without conflicts and copies", "Without conflicts \\& copies")]:
            r = dc[k]
            fh.write(f"{lab} & {n(r['rows'])} & {r['PR_AUC']:.4f} & {r['recall']:.4f} & {r['precision']:.4f} & {100*r['FPR']:.3f}\\\\\n")
        fh.write("\\midrule\n")
        fh.write(f"Clean pipeline (HGB) & {n(sum(cl[k] for k in ('TP','FP','FN','TN')))} & {cl['PR_AUC']:.4f} & {cl['recall']:.4f} & {cl['precision']:.4f} & {100*cl['FPR']:.3f}\\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")

env = res["env"]
M["EnvCPU"] = f"{env['cpu_cores']} CPU cores, {env['ram_gb']} GB RAM"
M["EnvVersions"] = f"Python {env['python']}, PyTorch {env['torch'].split('+')[0]}, scikit-learn {env['scikit-learn']}, pandas {env['pandas']}"

with open(f"{R}/numbers.tex", "w") as fh:
    fh.write("% AUTO-GENERATED by report/gen_numbers.py from artifacts/ -- do not edit by hand\n")
    for k, v in M.items():
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

# ---------- tables ----------
def tex_escape(s): return str(s).replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")

audit = pd.read_csv(f"{A}/task1_audit_table.csv")
with open(f"{R}/tables/audit.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}p{2.0cm}p{2.3cm}p{3.6cm}@{}}\n\\toprule\nFinding & Count & Conclusion\\\\\n\\midrule\n")
    for _, r in audit.iterrows():
        concl = tex_escape(r['Conclusion']).replace('->', r'$\rightarrow$')
        fh.write(f"{tex_escape(r['Finding'])} & {tex_escape(r['Count'])} & {concl}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

per_day.index = [i.replace("Fri-PM-", "Fri-") for i in per_day.index]
with open(f"{R}/tables/perday.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nSession & Rows & Attacks & Dup. & Confl. & NaN/Inf & Neg.\\\\\n\\midrule\n")
    for d, r in per_day.iterrows():
        fh.write(f"{d} & {n(r['rows'])} & {n(r['attack_rows'])} & {n(r['exact_dup_rows'])} & {n(r['conflict_rows'])} & "
                 f"{n(r['rows_with_NaN'] + r['rows_with_Inf'])} & {n(r['rows_with_negative'])}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

after = {k: sum(v.values()) for k, v in lps.items()}
before.index = [repair for repair in before.index]
import re
before.index = [re.sub(r"\s*[^\x00-\x7F]+\s*", " - ", i) for i in before.index]
with open(f"{R}/tables/splits.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\nLabel & Raw & Clean & Train & Val & Test\\\\\n\\midrule\n")
    for lab in sorted(after, key=lambda k: -before.get(k, 0)):
        v = lps[lab]
        fh.write(f"{tex_escape(lab.replace('Web Attack - ', 'Web '))} & {n(before.get(lab, 0))} & {n(after[lab])} & {n(v['train'])} & {n(v['val'])} & {n(v['test'])}\\\\\n")
    fh.write("\\midrule\n")
    fh.write(f"Total & {n(t1['rows'])} & {n(t2['rows_after_dedup'])} & {M['NTrain']} & {M['NVal']} & {M['NTest']}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{R}/tables/search.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lr@{\\hspace{1.2em}}lllr@{}}\n\\toprule\n\\multicolumn{2}{@{}c}{Logistic Regression} & \\multicolumn{4}{c@{}}{HistGradientBoosting}\\\\\n"
             "\\cmidrule(r){1-2}\\cmidrule(l){3-6}\n$C$ & PR-AUC & lr & leaves & weight & PR-AUC\\\\\n\\midrule\n")
    for i in range(max(len(lr_s), len(hgb_s))):
        a = f"{lr_s.iloc[i]['C']:g} & {lr_s.iloc[i]['val_PR_AUC']:.4f}" if i < len(lr_s) else " & "
        h = hgb_s.iloc[i]
        cw = "bal." if h["class_weight"] == "balanced" else "none"
        fh.write(f"{a} & {h['learning_rate']:g} & {int(h['max_leaf_nodes'])} & {cw} & {h['val_PR_AUC']:.5f}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

with open(f"{R}/tables/comparison.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\nModel & PR-AUC & F1 & Prec. & Recall & FPR (\\%) & ROC-AUC & Train (s) & Infer. (ms/10k)\\\\\n\\midrule\n")
    rows = [("Logistic Regression", "Logistic Regression"), ("HistGradientBoosting", "HistGradientBoosting"), ("MLP (mean $\\pm$ std, 3 seeds)", None)]
    for lab, key in rows:
        if key:
            r = cmp_.loc[key]
            fh.write(f"{lab} & {r['PR_AUC']:.4f} & {r['F1']:.4f} & {r['precision']:.4f} & {r['recall']:.4f} & {100*r['FPR']:.3f} & {r['ROC_AUC']:.4f} & {r['train_time_s']:.0f} & {r['infer_ms_per_10k']:.1f}\\\\\n")
        else:
            r, s = cmp_.loc["MLP (mean of 3 seeds)"], cmp_.loc["MLP (std of 3 seeds)"]
            fh.write(f"MLP (3 seeds) & {r['PR_AUC']:.4f} & {r['F1']:.4f} & {r['precision']:.4f} & {r['recall']:.4f} & {100*r['FPR']:.3f} & {r['ROC_AUC']:.4f} & {r['train_time_s']:.0f} & {r['infer_ms_per_10k']:.1f}\\\\\n")
            fh.write(f"\\quad $\\pm$ std & {s['PR_AUC']:.4f} & {s['F1']:.4f} & {s['precision']:.4f} & {s['recall']:.4f} & {100*s['FPR']:.3f} & {s['ROC_AUC']:.4f} & {s['train_time_s']:.0f} & --\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

plc = pl.drop(index="BENIGN")
with open(f"{R}/tables/perlabel.tex", "w") as fh:
    fh.write("\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nAttack label & Test $n$ & LR & HGB & MLP$_{42}$\\\\\n\\midrule\n")
    for lab, r in plc.iterrows():
        few = r["test_examples"] < 50
        def cell(col):
            v = r[col]
            return f"{int(round(v * r['test_examples']))}/{int(r['test_examples'])}" if few else f"{v:.3f}"
        fh.write(f"{tex_escape(lab.replace('Web Attack - ', 'Web '))} & {n(r['test_examples'])} & {cell('recall Logistic Regression')} & "
                 f"{cell('recall HistGradientBoosting')} & {cell('recall MLP (seed 42)')}\\\\\n")
    fh.write("\\bottomrule\n\\end{tabular}\n")

if t6:
    with open(f"{R}/tables/leakage.tex", "w") as fh:
        fh.write("\\begin{tabular}{@{}lrrr@{}}\n\\toprule\nMetric (test) & Naive & Clean & $\\Delta$\\\\\n\\midrule\n")
        for k, lab in [("PR_AUC", "PR-AUC"), ("ROC_AUC", "ROC-AUC"), ("F1", "F1"), ("precision", "Precision"), ("recall", "Recall"),
                       ("FPR", "FPR (\\%)"), ("accuracy", "Accuracy (\\%)")]:
            a, c = nv[k], cl[k]
            if k in ("FPR", "accuracy"): a, c = 100 * a, 100 * c
            d = 3 if k == "FPR" else 4
            fh.write(f"{lab} & {a:.{d}f} & {c:.{d}f} & {a - c:+.{d}f}\\\\\n")
        fh.write(f"Test rows & {n(t6['naive_test_rows'])} & {n(sum(cl[k] for k in ('TP','FP','FN','TN')))} & \\\\\n")
        fh.write(f"Test rows copied in train & {M['NaiveCopies']} & 0 & \\\\\n")
        fh.write("\\bottomrule\n\\end{tabular}\n")
print(f"wrote {len(M)} macros and tables")
