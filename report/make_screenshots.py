"""Render the notebook cells required as evidence (Appendix A) to PNG: code + output + execution counter.
Needs the executed notebooks, nbconvert and Google Chrome/Chromium.  Run from the repository root:
    python report/make_screenshots.py
Writes report/screenshots/A*.png and report/screenshots.tex (included by main.tex).
"""
import copy, os, shutil, subprocess, sys, tempfile
import nbformat
from nbconvert import HTMLExporter
from PIL import Image, ImageChops

OUT = "report/screenshots"
os.makedirs(OUT, exist_ok=True)
CHROME = next((c for c in ("google-chrome", "chromium", "chromium-browser", "chrome") if shutil.which(c)), None)
if CHROME is None:
    sys.exit("Chrome/Chromium not found")

SHOTS = [  # (notebook, unique text in the cell, caption)
    ("DLC_A1.ipynb", "n_label_nan = int(", "Task 1: label distribution per day and per attack label"),
    ("DLC_A1.ipynb", "feat_hash = pd.util.hash_pandas_object(df[FEATS]", "Task 1: counting exact duplicates and conflicting labels"),
    ("DLC_A1.ipynb", "audit = pd.DataFrame([", "Task 1: final audit table and per-day breakdown"),
    ("DLC_A1.ipynb", "rows_raw = len(df)", "Task 2: row counts before and after deduplication"),
    ("DLC_A1.ipynb", "prep = Pipeline([", "Task 2: preprocessing pipeline, fit on train and transform on validation and test"),
    ("DLC_A1.ipynb", "split_hash = {s:", "Task 2: overlap check between splits (0 / 0 / 0)"),
    ("DLC_A1.ipynb", "idx_train, idx_tmp = train_test_split", "Task 2: split sizes and label counts per split"),
    ("DLC_A1.ipynb", "lr_grid = [", "Task 3: hyper-parameter search and validation PR-AUC for both baselines"),
    ("DLC_A1.ipynb", "lr_model = LogisticRegression(C=best_lr", "Task 3: final baselines trained on the full training set"),
    ("DLC_A1.ipynb", "class MLP(nn.Module)", "Task 4: MLP model class and pos_weight"),
    ("DLC_A1.ipynb", "def train_mlp(", "Task 4: own training loop with early stopping on validation PR-AUC"),
    ("DLC_A1.ipynb", "mlp_models, mlp_hists, mlp_runs = {}", "Task 4: results of the three seeds with mean and standard deviation"),
    ("DLC_A1.ipynb", "fig, axes = plt.subplots(1, 3", "Task 4: learning curves"),
    ("DLC_A1.ipynb", "n_params = sum(", "Task 4: parameter count and timings"),
    ("DLC_A1.ipynb", "thr_rows = []", "Task 5: thresholds chosen on the validation set"),
    ("DLC_A1.ipynb", "TEST_SCORES, rows = {}, []", "Task 5: single test-set evaluation and metric table for all models"),
    ("DLC_A1.ipynb", "ConfusionMatrixDisplay(confusion_matrix(", "Task 5: PR curves and confusion matrix of the best model"),
    ("DLC_A1.ipynb", "tr = test_raw.assign(", "Task 5: recall per attack label with counts"),
    ("DLC_A1.ipynb", "SHOW = [", "Task 5: misclassified flows (false negatives and false positives)"),
    ("DLC_A1_task6_leakage.ipynb", "raw = load_raw()", "Task 6: naive (leaky) pipeline code"),
    ("DLC_A1_task6_leakage.ipynb", "train_hashes = set(", "Task 6: naive test rows with an exact copy in the training set"),
    ("DLC_A1_task6_leakage.ipynb", "naive_model = HistGradientBoostingClassifier(", "Task 6: naive vs clean metrics side by side"),
    ("DLC_A1_task6_leakage.ipynb", "labels_per_vec = pd.Series(", "Task 6: naive test set split by copies and conflicting labels"),
]
MAX_H = 3000  # px; very long outputs are cut at the bottom

CSS = "<style>body{background:#fff;margin:8px;} .jp-Notebook{padding:0 !important;} .jp-Cell{max-width:1500px;}</style>"
exporter = HTMLExporter(template_name="lab")
nbs = {}
tex = []
for k, (nb_name, needle, caption) in enumerate(SHOTS, 1):
    nb = nbs.setdefault(nb_name, nbformat.read(nb_name, as_version=4))
    cells = [c for c in nb.cells if c.cell_type == "code" and needle in c.source]
    assert len(cells) == 1, f"{needle!r}: found {len(cells)} cells"
    one = copy.deepcopy(nb); one.cells = [cells[0]]
    html, _ = exporter.from_notebook_node(one)
    html = html.replace("</head>", CSS + "</head>")
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "cell.html"); open(page, "w", encoding="utf-8").write(html)
        png = os.path.join(tmp, "shot.png")
        subprocess.run([CHROME, "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
                        f"--screenshot={png}", "--window-size=1500,5000", "--force-device-scale-factor=1.3",
                        "file://" + page], check=True, capture_output=True, timeout=120)
        im = Image.open(png).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        im = im.crop((0, 0, min(im.width, bbox[2] + 20), min(bbox[3] + 20, int(MAX_H * 1.3))))
    name = f"A{k}.png"; im.save(os.path.join(OUT, name))
    tex.append("\\begin{center}\n\\includegraphics[width=\\textwidth,height=0.86\\textheight,keepaspectratio]"
               f"{{screenshots/{name}}}\\\\[2pt]\n{{\\small Fig.~A{k}. {caption.replace('_', chr(92) + '_')}. Execution counter: "
               f"[{cells[0].execution_count}], notebook \\texttt{{{nb_name.replace('_', chr(92) + '_')}}}.}}\n\\end{{center}}\n")
    print(f"A{k}: {caption} -> {im.size}")
open("report/screenshots.tex", "w").write("\n".join(tex))
print("wrote report/screenshots.tex")
