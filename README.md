# DLC Assignment 1 — Leakage-Free Data Preparation and MLP-Based Intrusion Detection

Deep Learning in Cybersecurity (DLC), Astana IT University, Weeks 1–2.
Binary intrusion detection on **CIC-IDS2017** (`BENIGN = 0`, every attack = 1): data audit, leakage-free cleaning and splits,
Logistic Regression and HistGradientBoosting baselines, an MLP in PyTorch, test-set evaluation and a leakage experiment.

## Repository contents

| Path | What it is |
|---|---|
| `DLC_A1.ipynb` | Tasks 1–5, executed top to bottom with all outputs |
| `DLC_A1_task6_leakage.ipynb` | Task 6 (leakage experiment); run after `DLC_A1.ipynb` (fresh kernel keeps RAM under 8 GB) |
| `nb_source.py`, `task6_source.py` | The same notebooks as plain Python scripts (`# %%` cells), easier to diff and review |
| `requirements.txt` | Pinned library versions |
| `artifacts/split_manifest.csv.gz` | Split manifest: `row_id`, `split`, `day`, `label` for every kept row |
| `artifacts/results.json` | Every number reported in the report |
| `artifacts/task*.csv` | Audit tables, hyper-parameter searches, test metrics, per-label recall, error analysis |
| `figures/` | Figures used in the report |
| `report/` | Report: `main.tex` (IEEE conference template, Overleaf), `main.pdf`, generated `numbers.tex` and `tables/`, screenshots for Appendix A |

The dataset is **not** in the repository (assignment rule). Trained weights (`artifacts/*.pt`) are recreated by the notebook.

## 1. Data

1. Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page
   (<https://www.unb.ca/cic/datasets/ids-2017.html> → "Download this dataset" → `CIC-IDS-2017/CSVs`).
   Do **not** use `GeneratedLabelledFlows.zip` or the PCAPs.
2. Check the archive:
   ```bash
   md5sum MachineLearningCSV.zip      # expected: 4f83860afbf29cac8163854095bf6cf7
   ```
3. Unzip it into `data/` in the repository root. The 8 CSV files must end up in `data/MachineLearningCVE/`:
   ```bash
   unzip MachineLearningCSV.zip -d data/
   ```
   A different location can be given with the environment variable `CIC_DATA_DIR`.

## 2. Environment

Python 3.10 or newer. CPU is enough; no GPU is needed.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # CPU-only PyTorch is enough: pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 3. Run order

Run the two notebooks in this order, each top to bottom (Kernel → Restart & Run All):

```bash
jupyter nbconvert --to notebook --execute DLC_A1.ipynb --inplace --ExecutePreprocessor.timeout=-1
jupyter nbconvert --to notebook --execute DLC_A1_task6_leakage.ipynb --inplace --ExecutePreprocessor.timeout=-1
# optional: regenerate the report numbers, tables and Appendix A screenshots from the outputs, then build the PDF
python report/gen_numbers.py
python report/make_screenshots.py      # needs Google Chrome or Chromium
cd report && latexmk -pdf main.tex
```

| Section | Task |
|---|---|
| §0 | Setup: versions, hardware, seeds |
| §1 | Task 1 — data audit |
| §2 | Task 2 — cleaning, leakage-free 70/15/15 split, train-only preprocessing, overlap proof, manifest |
| §3 | Task 3 — Logistic Regression and HistGradientBoosting baselines (validation PR-AUC search) |
| §4 | Task 4 — MLP in PyTorch (own loop, `pos_weight`, Adam + weight decay, early stopping, 3 seeds) |
| §5 | Task 5 — thresholds on validation, single test evaluation, per-label recall, error analysis |
| §6 | Save `artifacts/results.json` |
| second notebook | Task 6 — naive (leaky) pipeline vs clean pipeline |

## 4. Seeds and reproducibility

* Global seed `42` for Python, NumPy, PyTorch and scikit-learn (`random_state`); MLP final runs use seeds `42, 43, 44`.
* The split is fully determined by the seed and the file order (`row_id` = position in the concatenation of the 8 CSV files in
  alphabetical order). `artifacts/split_manifest.csv.gz` lets anyone rebuild exactly the same train/validation/test sets.
* PyTorch CPU results can differ in the last digits between machines and thread counts; differences stay within the seed variation
  reported in §4 of the notebook.

## 5. Hardware used and run time

Reference run (outputs in the committed notebooks): Linux cloud VM, 2 CPU cores (x86_64), 7.8 GB RAM, no GPU; Python 3.13.18, PyTorch 2.16.0, scikit-learn 1.9.1, pandas 3.0.5, NumPy 2.5.3.

| Notebook | Run time |
|---|---|
| `DLC_A1.ipynb` (Tasks 1–5) | about 21 min |
| `DLC_A1_task6_leakage.ipynb` (Task 6) | about 3 min |

Peak memory use was about 3 GB. Most of the time is the MLP (3 seeds × 4–7 min).

**If your computer has 8 GB RAM and runs out of memory:** close other programs first. If it still fails, set the environment variable
`BENIGN_FRAC=0.5` (keeps every attack row and a random half of the benign rows) and **state this data change in the report**.

## 6. Method in one paragraph

Identical columns (incl. `Fwd Header Length.1`) and `Destination Port` are removed first; then labels are repaired, `Infinity` is turned
into `NaN`, negative values are clipped at 0 (with a flag for the `-1` "window not observed" value); then exact duplicates and all rows of
conflicting duplicates are removed; only then is the data split 70/15/15, stratified by the original attack label. Imputation, removal of
constant columns, `log1p` and standard scaling are a scikit-learn `Pipeline` fitted on the training set only. All models use the same
splits and features, hyper-parameters and early stopping use validation PR-AUC, the threshold is the maximum-F1 threshold on validation,
and the test set is scored once.

## 7. Use of AI tools

The code in this repository was written with the help of an AI assistant (Claude, Anthropic), which the instructor allowed for this
assignment. The disclosure (tool, purpose, what was verified by the author) is in Appendix B of the report.
