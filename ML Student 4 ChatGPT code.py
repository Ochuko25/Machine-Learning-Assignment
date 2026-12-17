from __future__ import annotations
"""Settings shared by every module of the ChatGPT pipeline.

All values are those used in ChatGPT's original script (original/diabetes_model_comparison.py).
Only the ANALYSIS_* settings at the bottom belong to the added threshold / split analyses.
"""
SEED = 42
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"

PHYSIOLOGICAL_BOUNDS = {
    "Pregnancies": (0, 20), "Glucose": (20, 400), "BloodPressure": (30, 200),
    "SkinThickness": (1, 100), "Insulin": (1, 1000), "BMI": (10, 80),
    "DiabetesPedigreeFunction": (0, 3), "Age": (18, 100),
}
ZERO_IS_MISSING = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}

SPLITS = [("80:20", 0.20), ("70:30", 0.30)]
CV_FOLDS = 5
SEARCH_ITERATIONS = 12
SEARCH_SCORING = "average_precision"
THRESHOLD = 0.50

ANALYSIS_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
ANALYSIS_SPLIT_SEEDS = list(range(1000, 1050))


"""Dataset preparation: parsing, cleaning, repair counting and validation.

load_and_clean() is ChatGPT's original logic, moved here unchanged. validate_cleaned() is an addition:
post-conditions the cleaned table must satisfy, each recorded with expected and observed values.
"""


import re

import numpy as np
import pandas as pd

from config import FEATURES, PHYSIOLOGICAL_BOUNDS, TARGET, ZERO_IS_MISSING


def numeric_value(value):
    """Parse quoted numbers, decimal commas and common unit suffixes."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower().replace('"', '').replace("'", "")
    if s in {"", "?", "na", "n/a", "nan", "none", "null", "missing", "-", "—"}:
        return np.nan
    s = s.replace(",", ".")
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", s)
    return float(match.group()) if match else np.nan


def normalize_label(value):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "pos", "diabetic"}:
        return 1
    if s in {"0", "0.0", "no", "n", "false", "negative", "neg", "non-diabetic", "nondiabetic"}:
        return 0
    return np.nan


def load_and_clean(path):
    raw = pd.read_excel(path, sheet_name=0, header=None, dtype=object)
    header_idx = None
    for i in range(min(10, len(raw))):
        vals = [str(x).strip().lower() for x in raw.iloc[i].tolist()]
        if any("pregnan" in x for x in vals) and any("outcome" in x or "target" in x for x in vals):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not identify the header row.")
    frame = raw.iloc[header_idx + 1:].copy()
    frame.columns = raw.iloc[header_idx].astype(str).str.strip()
    if frame.shape[1] != 9:
        raise ValueError(f"Expected 9 columns, found {frame.shape[1]}.")
    frame.columns = FEATURES + [TARGET]
    frame = frame.dropna(how="all").reset_index(drop=True)
    counts = {"input_rows": len(frame), "numeric_text_parsed": 0,
              "text_cells_unparseable_or_placeholder": 0, "target_labels_normalized": 0,
              "invalid_target_rows_dropped": 0, "zero_sentinel_to_missing": 0,
              "physiologically_impossible_to_missing": 0, "duplicate_rows_removed": 0}
    for col in FEATURES:
        original = frame[col].copy()
        parsed = original.map(numeric_value)
        counts["numeric_text_parsed"] += int(sum(
            isinstance(a, str) and pd.notna(b) for a, b in zip(original, parsed)))
        counts["text_cells_unparseable_or_placeholder"] += int(sum(
            isinstance(a, str) and pd.isna(b) for a, b in zip(original, parsed)))
        frame[col] = parsed
    original_y = frame[TARGET].copy()
    y = original_y.map(normalize_label)
    counts["target_labels_normalized"] = int((original_y.astype(str).str.strip() != y.astype(str)).sum())
    counts["invalid_target_rows_dropped"] = int(y.isna().sum())
    frame[TARGET] = y
    frame = frame.loc[frame[TARGET].notna()].copy()
    frame[TARGET] = frame[TARGET].astype(int)
    for col in FEATURES:
        if col in ZERO_IS_MISSING:
            z = frame[col].eq(0)
            counts["zero_sentinel_to_missing"] += int(z.sum())
            frame.loc[z, col] = np.nan
        lo, hi = PHYSIOLOGICAL_BOUNDS[col]
        bad = frame[col].notna() & ((frame[col] < lo) | (frame[col] > hi))
        counts["physiologically_impossible_to_missing"] += int(bad.sum())
        frame.loc[bad, col] = np.nan
    before = len(frame)
    frame = frame.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)
    counts["duplicate_rows_removed"] = before - len(frame)
    counts["final_rows"] = len(frame)
    counts["remaining_missing_feature_cells"] = int(frame[FEATURES].isna().sum().sum())
    return frame, counts


def validate_cleaned(frame: pd.DataFrame, counts: dict) -> pd.DataFrame:
    """Post-conditions of the cleaned table (ADDED). Raises if any check fails."""
    rows = []

    def chk(name, expected, observed):
        rows.append({"check": name, "expected": expected, "observed": observed,
                     "passed": bool(expected == observed)})

    chk("columns are the 8 predictors + Outcome", FEATURES + [TARGET], list(frame.columns))
    chk("Outcome is binary 0/1", [0, 1], sorted(frame[TARGET].unique().tolist()))
    chk("row accounting: input - invalid labels - duplicates = final",
        counts["input_rows"] - counts["invalid_target_rows_dropped"] - counts["duplicate_rows_removed"],
        len(frame))
    chk("no exact duplicates remain", 0, int(frame.duplicated().sum()))
    chk("all feature columns numeric", True,
        bool(all(np.issubdtype(t, np.number) for t in frame[FEATURES].dtypes)))
    for col in sorted(ZERO_IS_MISSING):
        chk(f"{col}: no zeros remain", 0, int((frame[col] == 0).sum()))
    for col, (lo, hi) in PHYSIOLOGICAL_BOUNDS.items():
        v = frame[col].dropna()
        chk(f"{col}: observed values within [{lo}, {hi}]", True, bool(((v >= lo) & (v <= hi)).all()))
    chk("missing-cell count equals the logged count", counts["remaining_missing_feature_cells"],
        int(frame[FEATURES].isna().sum().sum()))
    out = pd.DataFrame(rows)
    if not out["passed"].all():
        raise AssertionError("cleaning validation failed:\n" + out[~out["passed"]].to_string())
    return out


"""Exploratory data analysis plots (ChatGPT's original four figures, unchanged)."""


from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns

from config import FEATURES, TARGET


def run_eda(data, out: Path):
    sns.set_theme(style="whitegrid")
    y = data[TARGET]

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts().sort_index()
    ax.bar(["No diabetes (0)", "Diabetes (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set(title="Class balance after cleaning", ylabel="Patient rows")
    fig.tight_layout(); fig.savefig(out / "01_class_balance.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for col, ax in zip(FEATURES, axes.flat):
        sns.histplot(data=data, x=col, hue=TARGET, bins=25, element="step",
                     stat="density", common_norm=False, ax=ax)
        ax.set_title(col)
    fig.suptitle("Feature distributions by diabetes label")
    fig.tight_layout(); fig.savefig(out / "02_feature_distributions.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(data[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Pearson correlation matrix")
    fig.tight_layout(); fig.savefig(out / "03_correlations.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    (data[FEATURES].isna().mean() * 100).sort_values(ascending=False).plot.bar(ax=ax)
    ax.set(title="Missing measurements after cleaning", ylabel="Missing cells (%)")
    fig.tight_layout(); fig.savefig(out / "04_missingness.png", dpi=160); plt.close(fig)


"""Random Forest and XGBoost: pipelines, search spaces and tuning (ChatGPT's original definitions)."""


from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from config import CV_FOLDS, SEARCH_SCORING, SEED

RF_SPACE = {"model__n_estimators": [200, 400, 600],
            "model__max_depth": [None, 4, 7, 10, 14],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.7, 1.0]}

XGB_SPACE = {"model__n_estimators": [150, 250, 400, 600],
             "model__max_depth": [2, 3, 4, 5],
             "model__learning_rate": [0.02, 0.04, 0.07, 0.1],
             "model__subsample": [0.7, 0.85, 1.0],
             "model__colsample_bytree": [0.7, 0.85, 1.0],
             "model__min_child_weight": [1, 3, 5],
             "model__reg_lambda": [1, 3, 8]}


def make_models(y_train):
    """Baseline pipelines. Both models get class weighting (balanced_subsample / scale_pos_weight)."""
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    ratio = neg / pos
    rf = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                   ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1,
                                                    class_weight="balanced_subsample"))])
    xgb = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("model", XGBClassifier(random_state=SEED, n_jobs=1,
                                            eval_metric="logloss", objective="binary:logistic",
                                            scale_pos_weight=ratio, tree_method="hist"))])
    return rf, RF_SPACE, xgb, XGB_SPACE


def tune(baseline, space, X_train, y_train, n_iter):
    """Randomised search on TRAINING rows only; 5-fold stratified CV, average precision."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(baseline, space, n_iter=n_iter, scoring=SEARCH_SCORING, cv=cv,
                                random_state=SEED, n_jobs=1, refit=True, verbose=0,
                                error_score="raise")
    search.fit(X_train, y_train)
    return search


"""Evaluation: headline metrics, diagnostics plots, threshold sensitivity, split comparison.

Original (ChatGPT): metrics_row, confusion_matrix_plot, importance, progress_curve, importance_plots.
Added (same method as the Claude folder, for a like-for-like comparison):
    threshold_analysis - test metrics for thresholds 0.05-0.95 plus thresholds chosen on TRAINING
                         out-of-fold predictions (F1-optimal, recall >= 0.80)
    split_analysis     - 50 random stratified splits per proportion, default and tuned configurations
"""


from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from config import (ANALYSIS_SPLIT_SEEDS, ANALYSIS_THRESHOLDS, FEATURES, SEED, SPLITS, TARGET)
from models import make_models

COL = {"Random Forest": "#2e8b57", "XGBoost": "#e8742a"}


def slug(s):
    return s.lower().replace(" ", "_").replace(":", "-")


def metrics_row(y, pred, prob, model, split, kind, train_n, test_n, cv_ap=np.nan, train_ap=np.nan):
    return {"split": split, "model": model, "version": kind, "train_rows": train_n,
            "test_rows": test_n, "cv_train_PR_AUC": cv_ap, "train_PR_AUC": train_ap,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, prob),
            "PR_AUC": average_precision_score(y, prob)}


def confusion_matrix_plot(yte, pred, model_name, split_name, out: Path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["No diabetes", "Diabetes"],
                                            cmap="Blues", ax=ax)
    ax.set_title(f"{model_name} tuned — {split_name}")
    fig.tight_layout()
    fig.savefig(out / f"cm_{slug(model_name)}_{slug(split_name)}.png", dpi=160)
    plt.close(fig)


def importance(tuned, Xte, yte):
    pi = permutation_importance(tuned, Xte, yte, scoring="average_precision",
                                n_repeats=10, random_state=SEED, n_jobs=1)
    return [(f, m, s) for f, m, s in zip(FEATURES, pi.importances_mean, pi.importances_std)]


def progress_curve(tuned, model_name, split_name, Xtr, ytr, Xte, yte, out: Path):
    """Diagnostic only: refit the tuned configuration with increasing tree counts."""
    sizes = ([50, 100, 200, 400, 600] if model_name == "Random Forest"
             else [50, 100, 150, 250, 400, 600])
    max_n = int(tuned.named_steps["model"].get_params()["n_estimators"])
    sizes = sorted(set([n for n in sizes if n <= max_n] + [max_n]))
    tr, te = [], []
    for n in sizes:
        cand = clone(tuned)
        cand.set_params(model__n_estimators=n)
        cand.fit(Xtr, ytr)
        tr.append(average_precision_score(ytr, cand.predict_proba(Xtr)[:, 1]))
        te.append(average_precision_score(yte, cand.predict_proba(Xte)[:, 1]))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sizes, tr, marker="o", label="Training PR-AUC")
    ax.plot(sizes, te, marker="o", label="Holdout PR-AUC")
    ax.set(xlabel="Number of trees", ylabel="Average precision (PR-AUC)",
           title=f"{model_name} tree-count progress — {split_name}")
    ax.legend(); fig.tight_layout()
    fig.savefig(out / f"progress_{slug(model_name)}_{slug(split_name)}.png", dpi=160)
    plt.close(fig)


def importance_plots(imp: pd.DataFrame, out: Path):
    for split_name, _ in SPLITS:
        for model_name in ["Random Forest", "XGBoost"]:
            sub = imp[(imp.split == split_name) & (imp.model == model_name)].sort_values("importance_mean")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(sub.feature, sub.importance_mean, xerr=sub.importance_std)
            ax.set(title=f"Holdout permutation importance — {model_name}, {split_name}",
                   xlabel="Decrease in average precision when permuted")
            fig.tight_layout()
            fig.savefig(out / f"importance_{slug(model_name)}_{slug(split_name)}.png", dpi=160)
            plt.close(fig)


def overfitting_table(fitted: list[dict], out: Path):
    """Train versus test ROC-AUC of the tuned models (ADDED; the original reported train PR-AUC only)."""
    rows = []
    for f in fitted:
        tr = roc_auc_score(f["ytr"], f["tuned"].predict_proba(f["Xtr"])[:, 1])
        te = roc_auc_score(f["yte"], f["prob"])
        rows.append({"split": f["split"], "model": f["model"], "train_roc_auc": tr, "test_roc_auc": te,
                     "gap_train_minus_test": tr - te})
    d = pd.DataFrame(rows)
    d.to_csv(out / "overfitting_check.csv", index=False)
    return d


def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": t, "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "specificity": tn / (tn + fp),
            "f1": f1_score(y, pred, zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "mcc": matthews_corrcoef(y, pred), "accuracy": (tp + tn) / len(y),
            "predicted_positive": int(pred.sum()), "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn)}


def oof_thresholds(tuned, Xtr, ytr):
    """Thresholds chosen from TRAINING-only out-of-fold probabilities."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(clone(tuned), Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f1 = [f1_score(ytr, (oof >= t).astype(int)) for t in grid]
    rec = [recall_score(ytr, (oof >= t).astype(int)) for t in grid]
    ok = [t for t, r in zip(grid, rec) if r >= 0.80]
    return float(grid[int(np.argmax(f1))]), float(max(ok)) if ok else float("nan")


def threshold_analysis(fitted: list[dict], out: Path):
    """fitted: dicts with split, model, tuned (pipeline), Xtr, ytr, yte, prob."""
    sweep, summ = [], []
    for f in fitted:
        for t in ANALYSIS_THRESHOLDS:
            sweep.append({"split": f["split"], "model": f["model"], **metrics_at(f["yte"], f["prob"], t)})
        t_f1, t_rec = oof_thresholds(f["tuned"], f["Xtr"], f["ytr"])
        for label, t in [("0.50 (default)", 0.5), ("OOF F1-optimal", t_f1), ("OOF recall>=0.80", t_rec)]:
            if np.isnan(t):
                continue
            summ.append({"split": f["split"], "model": f["model"], "rule": label,
                         **metrics_at(f["yte"], f["prob"], t),
                         "roc_auc": roc_auc_score(f["yte"], f["prob"]),
                         "pr_auc": average_precision_score(f["yte"], f["prob"]),
                         "prevalence": float(f["yte"].mean())})
    sw, su = pd.DataFrame(sweep), pd.DataFrame(summ)
    sw.to_csv(out / "threshold_sweep.csv", index=False)
    su.to_csv(out / "threshold_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (split, _) in zip(axes, SPLITS):
        for name in COL:
            d = sw[(sw.split == split) & (sw.model == name)]
            ax.plot(d.threshold, d.recall, color=COL[name], lw=2, label=f"{name} recall")
            ax.plot(d.threshold, d.precision, color=COL[name], lw=2, ls="--", label=f"{name} precision")
            ax.plot(d.threshold, d.f1, color=COL[name], lw=1.2, ls=":", label=f"{name} F1")
        ax.axvline(0.5, color="grey", lw=0.8)
        ax.set(title=f"Tuned models, test set {split}", xlabel="Decision threshold", ylim=(0, 1.02))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Metric value")
    axes[1].legend(fontsize=7, ncol=2, loc="lower center")
    fig.tight_layout()
    fig.savefig(out / "threshold_sensitivity.png", dpi=170)
    plt.close(fig)
    return sw, su


def split_analysis(X, y, tuned_params: dict, out: Path):
    """tuned_params[(split_label, model_name)] -> best_params dict (tuned on the seed-42 training rows)."""
    rows = []
    for split, ts in SPLITS:
        for s in ANALYSIS_SPLIT_SEEDS:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ts, stratify=y, random_state=s)
            rf, _, xgb, _ = make_models(ytr)
            for name, base in [("Random Forest", rf), ("XGBoost", xgb)]:
                for kind in ["default", "tuned"]:
                    m = clone(base)
                    if kind == "tuned":
                        m.set_params(**tuned_params[(split, name)])
                    p = m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
                    pred = (p >= 0.5).astype(int)
                    rows.append({"split": split, "seed": s, "model": name, "config": kind,
                                 "n_test": len(yte), "roc_auc": roc_auc_score(yte, p),
                                 "accuracy": float((pred == yte).mean()),
                                 "recall": recall_score(yte, pred), "f1": f1_score(yte, pred)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "split_analysis.csv", index=False)
    s = d.groupby(["config", "model", "split"])[["roc_auc", "accuracy", "recall", "f1"]].agg(["mean", "std"]).round(4)
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.reset_index().to_csv(out / "split_analysis_summary.csv", index=False)
    t80 = set(train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)[1].index)
    t70 = set(train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)[1].index)
    pd.DataFrame([{"test_80_20": len(t80), "test_70_30": len(t70), "shared": len(t80 & t70),
                   "share_of_80_20_test_in_70_30_test": len(t80 & t70) / len(t80)}]
                 ).to_csv(out / "split_overlap.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, kind in zip(axes, ["default", "tuned"]):
        data, labels, colors = [], [], []
        for name in COL:
            for split, _ in SPLITS:
                data.append(d[(d.config == kind) & (d.model == name) & (d.split == split)].roc_auc.values)
                labels.append(f"{name.replace('Random Forest', 'RF')}\n{split}")
                colors.append(COL[name])
        bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.6)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(0.55)
        ax.set(title=f"{kind.capitalize()} configuration, {len(ANALYSIS_SPLIT_SEEDS)} random splits",
               ylabel="Test ROC-AUC")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "split_variability.png", dpi=170)
    plt.close(fig)
    return d


"""ChatGPT pipeline entry point: data preparation -> EDA -> models -> evaluation.

    pip install -r requirements.txt
    python run_all.py --input MLNN_assignment_data_2026A.xlsx

Modules: config.py (settings), data_prep.py (cleaning + validation), eda.py (plots),
models.py (pipelines, search spaces, tuning), evaluation.py (metrics, threshold and split analyses).
The model code is ChatGPT's original (original/diabetes_model_comparison.py), reorganised without
changing any setting; the run reproduces that script's metrics exactly on the same library versions.
"""


import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

import config as C
from data_prep import load_and_clean, validate_cleaned
from eda import run_eda
from evaluation import (confusion_matrix_plot, importance, importance_plots, metrics_row,
                        overfitting_table, progress_curve, slug, split_analysis, threshold_analysis)
from models import make_models, tune
from sklearn.metrics import average_precision_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--output", default="diabetes_results")
    ap.add_argument("--search-iterations", type=int, default=C.SEARCH_ITERATIONS)
    ap.add_argument("--skip-analysis", action="store_true", help="skip the added threshold/split analyses")
    args = ap.parse_args()
    t0 = time.perf_counter()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    data, repairs = load_and_clean(args.input)
    validation = validate_cleaned(data, repairs)
    data.to_csv(out / "cleaned_data.csv", index=False)
    pd.DataFrame([{"repair": k, "count": v} for k, v in repairs.items()]).to_csv(out / "repair_counts.csv", index=False)
    validation.to_csv(out / "cleaning_validation.csv", index=False)
    X, y = data[C.FEATURES], data[C.TARGET]

    run_eda(data, out)

    all_metrics, importance_rows, fitted, tuned_params, preds = [], [], [], {}, []
    for split_name, test_size in C.SPLITS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y, random_state=C.SEED)
        rf, rf_space, xgb, xgb_space = make_models(ytr)
        for model_name, baseline, space in [("Random Forest", rf, rf_space), ("XGBoost", xgb, xgb_space)]:
            baseline.fit(Xtr, ytr)
            bp = baseline.predict_proba(Xte)[:, 1]
            all_metrics.append(metrics_row(yte, (bp >= C.THRESHOLD).astype(int), bp, model_name, split_name,
                                           "baseline", len(Xtr), len(Xte),
                                           train_ap=average_precision_score(ytr, baseline.predict_proba(Xtr)[:, 1])))
            search = tune(baseline, space, Xtr, ytr, args.search_iterations)
            tuned = search.best_estimator_
            prob = tuned.predict_proba(Xte)[:, 1]
            row = metrics_row(yte, (prob >= C.THRESHOLD).astype(int), prob, model_name, split_name, "tuned",
                              len(Xtr), len(Xte), cv_ap=search.best_score_,
                              train_ap=average_precision_score(ytr, tuned.predict_proba(Xtr)[:, 1]))
            row["best_params"] = str(search.best_params_)
            all_metrics.append(row)
            tuned_params[(split_name, model_name)] = dict(search.best_params_)
            pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
                .assign(split=split_name, model=model_name).to_csv(
                    out / f"search_trials_{slug(model_name)}_{slug(split_name)}.csv", index=False)
            for k, p in [("baseline", bp), ("tuned", prob)]:
                preds.append(pd.DataFrame({"split": split_name, "model": model_name, "version": k,
                                           "row_index": yte.index, "y_true": yte.values, "prob": p}))
            confusion_matrix_plot(yte, (prob >= C.THRESHOLD).astype(int), model_name, split_name, out)
            for f, m, s in importance(tuned, Xte, yte):
                importance_rows.append({"split": split_name, "model": model_name, "feature": f,
                                        "importance_mean": m, "importance_std": s})
            progress_curve(tuned, model_name, split_name, Xtr, ytr, Xte, yte, out)
            fitted.append({"split": split_name, "model": model_name, "tuned": tuned,
                           "Xtr": Xtr, "ytr": ytr, "yte": yte, "prob": prob})
    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    imp = pd.DataFrame(importance_rows)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    importance_plots(imp, out)
    pd.concat(preds).to_csv(out / "test_predictions.csv", index=False)
    json.dump({f"{s} | {m}": p for (s, m), p in tuned_params.items()}, open(out / "best_params.json", "w"), indent=2)
    joblib.dump({f"{f['split']} | {f['model']}": f["tuned"] for f in fitted}, out / "tuned_models.joblib")

    overfitting_table(fitted, out)

    if not args.skip_analysis:
        threshold_analysis(fitted, out)
        split_analysis(X, y, tuned_params, out)

    elapsed = time.perf_counter() - t0
    import numpy, sklearn, xgboost
    json.dump({"python": platform.python_version(), "platform": platform.platform(),
               "numpy": numpy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
               "xgboost": xgboost.__version__, "runtime_seconds": round(elapsed, 1),
               "search_iterations": args.search_iterations}, open(out / "run_info.json", "w"), indent=2)

    pd.set_option("display.max_columns", None)
    print("\nCLEANING COUNTS"); print(pd.Series(repairs).to_string())
    print("\nVALIDATION:", int(validation.passed.sum()), "of", len(validation), "checks passed")
    print("\nMETRICS (test set, threshold 0.50)")
    print(metrics.drop(columns=["best_params"], errors="ignore").round(4).to_string(index=False))
    print(f"\nAll outputs saved to {out.resolve()}  ({elapsed:.0f} s)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()


"""
Random Forest vs XGBoost for the supplied diabetes-screening workbook.

Run:
    pip install -r requirements.txt
    python diabetes_model_comparison.py --input MLNN_assignment_data_2026A.xlsx

Assumptions:
* The first non-empty row is the header; the first sheet is the data sheet.
* Target positive spellings/values map to 1; negative spellings/values map to 0.
* In this Pima-style dataset, zero in glucose, blood pressure, skin thickness,
  insulin, and BMI is treated as a missing measurement (not a true physiology).
  Zero pregnancies is valid. Age must be 18..100; other conservative bounds are
  documented in PHYSIOLOGICAL_BOUNDS below.
* Exact duplicate records after cleaning are removed. No fuzzy duplicate
  detection is attempted because similar measurements can be real patients.
* The two stratified holdouts are evaluated independently. Search/tuning uses
  training data only. Imputation is fitted inside CV/model pipelines.
* PR-AUC is average precision; it is emphasized because the positive class is
  the screening target and may be the minority. Threshold remains 0.50 for
  transparent, reproducible comparison; clinical deployment needs threshold
  selection against costs/capacity on separate validation data.

Outputs are written to ./diabetes_results:
  cleaned_data.csv, repair_counts.csv, metrics.csv, confusion matrices,
  EDA plots, progress plots, and feature-importance plots.
"""

import argparse, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     RandomizedSearchCV, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

SEED = 42
FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
TARGET = "Outcome"
PHYSIOLOGICAL_BOUNDS = {
    "Pregnancies": (0, 20), "Glucose": (20, 400), "BloodPressure": (30, 200),
    "SkinThickness": (1, 100), "Insulin": (1, 1000), "BMI": (10, 80),
    "DiabetesPedigreeFunction": (0, 3), "Age": (18, 100),
}
ZERO_IS_MISSING = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}

def numeric_value(value):
    """Parse quoted numbers, decimal commas and common unit suffixes."""
    if pd.isna(value): return np.nan
    s = str(value).strip().lower().replace('"', '').replace("'", "")
    if s in {"", "?", "na", "n/a", "nan", "none", "null", "missing", "-", "—"}:
        return np.nan
    s = s.replace(",", ".")
    match = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", s)
    return float(match.group()) if match else np.nan

def normalize_label(value):
    if pd.isna(value): return np.nan
    s = str(value).strip().lower()
    if s in {"1", "1.0", "yes", "y", "true", "positive", "pos", "diabetic"}: return 1
    if s in {"0", "0.0", "no", "n", "false", "negative", "neg", "non-diabetic", "nondiabetic"}: return 0
    return np.nan

def load_and_clean(path):
    raw = pd.read_excel(path, sheet_name=0, header=None, dtype=object)
    header_idx = None
    for i in range(min(10, len(raw))):
        vals = [str(x).strip().lower() for x in raw.iloc[i].tolist()]
        if any("pregnan" in x for x in vals) and any("outcome" in x or "target" in x for x in vals):
            header_idx = i; break
    if header_idx is None: raise ValueError("Could not identify the header row.")
    frame = raw.iloc[header_idx + 1:].copy()
    frame.columns = raw.iloc[header_idx].astype(str).str.strip()
    if frame.shape[1] != 9: raise ValueError(f"Expected 9 columns, found {frame.shape[1]}.")
    frame.columns = FEATURES + [TARGET]
    frame = frame.dropna(how="all").reset_index(drop=True)
    counts = {"input_rows": len(frame), "numeric_text_parsed": 0,
              "text_cells_unparseable_or_placeholder": 0, "target_labels_normalized": 0,
              "invalid_target_rows_dropped": 0, "zero_sentinel_to_missing": 0,
              "physiologically_impossible_to_missing": 0, "duplicate_rows_removed": 0}
    for col in FEATURES:
        original = frame[col].copy()
        parsed = original.map(numeric_value)
        counts["numeric_text_parsed"] += int(sum(
            isinstance(a, str) and pd.notna(b) for a, b in zip(original, parsed)))
        counts["text_cells_unparseable_or_placeholder"] += int(sum(
            isinstance(a, str) and pd.isna(b) for a, b in zip(original, parsed)))
        frame[col] = parsed
    original_y = frame[TARGET].copy()
    y = original_y.map(normalize_label)
    counts["target_labels_normalized"] = int((original_y.astype(str).str.strip() != y.astype(str)).sum())
    counts["invalid_target_rows_dropped"] = int(y.isna().sum())
    frame[TARGET] = y
    frame = frame.loc[frame[TARGET].notna()].copy()
    frame[TARGET] = frame[TARGET].astype(int)
    for col in FEATURES:
        if col in ZERO_IS_MISSING:
            z = frame[col].eq(0)
            counts["zero_sentinel_to_missing"] += int(z.sum())
            frame.loc[z, col] = np.nan
        lo, hi = PHYSIOLOGICAL_BOUNDS[col]
        bad = frame[col].notna() & ((frame[col] < lo) | (frame[col] > hi))
        counts["physiologically_impossible_to_missing"] += int(bad.sum())
        frame.loc[bad, col] = np.nan
    before = len(frame)
    frame = frame.drop_duplicates(subset=FEATURES + [TARGET]).reset_index(drop=True)
    counts["duplicate_rows_removed"] = before - len(frame)
    counts["final_rows"] = len(frame)
    counts["remaining_missing_feature_cells"] = int(frame[FEATURES].isna().sum().sum())
    return frame, counts

def make_models(y_train):
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    ratio = neg / pos
    rf = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                   ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1,
                       class_weight="balanced_subsample"))])
    xgb = Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                    ("model", XGBClassifier(random_state=SEED, n_jobs=1,
                       eval_metric="logloss", objective="binary:logistic",
                       scale_pos_weight=ratio, tree_method="hist"))])
    rf_space = {"model__n_estimators": [200, 400, 600],
                "model__max_depth": [None, 4, 7, 10, 14],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.7, 1.0]}
    xgb_space = {"model__n_estimators": [150, 250, 400, 600],
                 "model__max_depth": [2, 3, 4, 5],
                 "model__learning_rate": [0.02, 0.04, 0.07, 0.1],
                 "model__subsample": [0.7, 0.85, 1.0],
                 "model__colsample_bytree": [0.7, 0.85, 1.0],
                 "model__min_child_weight": [1, 3, 5],
                 "model__reg_lambda": [1, 3, 8]}
    return rf, rf_space, xgb, xgb_space

def metrics_row(y, pred, prob, model, split, kind, train_n, test_n, cv_ap=np.nan, train_ap=np.nan):
    return {"split": split, "model": model, "version": kind, "train_rows": train_n,
            "test_rows": test_n, "cv_train_PR_AUC": cv_ap, "train_PR_AUC": train_ap,
            "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, prob),
            "PR_AUC": average_precision_score(y, prob)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="MLNN_assignment_data_2026A.xlsx")
    ap.add_argument("--output", default="diabetes_results")
    ap.add_argument("--search-iterations", type=int, default=12,
                    help="Equal randomized-search budget per model and split.")
    args = ap.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    data, repairs = load_and_clean(args.input)
    data.to_csv(out / "cleaned_data.csv", index=False)
    pd.DataFrame([{"repair": k, "count": v} for k, v in repairs.items()]).to_csv(out / "repair_counts.csv", index=False)
    X, y = data[FEATURES], data[TARGET]

    fig, ax = plt.subplots(figsize=(6, 4))
    counts = y.value_counts().sort_index()
    ax.bar(["No diabetes (0)", "Diabetes (1)"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set(title="Class balance after cleaning", ylabel="Patient rows")
    fig.tight_layout(); fig.savefig(out / "01_class_balance.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for col, ax in zip(FEATURES, axes.flat):
        sns.histplot(data=data, x=col, hue=TARGET, bins=25, element="step",
                     stat="density", common_norm=False, ax=ax)
        ax.set_title(col)
    fig.suptitle("Feature distributions by diabetes label")
    fig.tight_layout(); fig.savefig(out / "02_feature_distributions.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(data[FEATURES + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Pearson correlation matrix")
    fig.tight_layout(); fig.savefig(out / "03_correlations.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    (data[FEATURES].isna().mean() * 100).sort_values(ascending=False).plot.bar(ax=ax)
    ax.set(title="Missing measurements after cleaning", ylabel="Missing cells (%)")
    fig.tight_layout(); fig.savefig(out / "04_missingness.png", dpi=160); plt.close(fig)

    all_metrics, importance_rows = [], []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for split_name, test_size in [("80:20", .20), ("70:30", .30)]:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                              stratify=y, random_state=SEED)
        rf, rf_space, xgb, xgb_space = make_models(ytr)
        for model_name, baseline, space in [("Random Forest", rf, rf_space),
                                            ("XGBoost", xgb, xgb_space)]:
            baseline.fit(Xtr, ytr)
            bp = baseline.predict_proba(Xte)[:, 1]
            all_metrics.append(metrics_row(yte, (bp >= .5).astype(int), bp,
                                model_name, split_name, "baseline", len(Xtr), len(Xte),
                                train_ap=average_precision_score(ytr, baseline.predict_proba(Xtr)[:,1])))
            search = RandomizedSearchCV(baseline, space, n_iter=args.search_iterations,
                         scoring="average_precision", cv=cv, random_state=SEED,
                         n_jobs=1, refit=True, verbose=0, error_score="raise")
            search.fit(Xtr, ytr)
            tuned = search.best_estimator_
            prob = tuned.predict_proba(Xte)[:, 1]
            train_prob = tuned.predict_proba(Xtr)[:, 1]
            row = metrics_row(yte, (prob >= .5).astype(int), prob, model_name,
                              split_name, "tuned", len(Xtr), len(Xte),
                              cv_ap=search.best_score_,
                              train_ap=average_precision_score(ytr, train_prob))
            row["best_params"] = str(search.best_params_)
            all_metrics.append(row)

            fig, ax = plt.subplots(figsize=(4.5, 4))
            ConfusionMatrixDisplay.from_predictions(yte, (prob >= .5).astype(int),
                    display_labels=["No diabetes", "Diabetes"], cmap="Blues", ax=ax)
            ax.set_title(f"{model_name} tuned — {split_name}")
            fig.tight_layout()
            fig.savefig(out / f"cm_{model_name.lower().replace(' ','_')}_{split_name.replace(':','-')}.png", dpi=160)
            plt.close(fig)

            pi = permutation_importance(tuned, Xte, yte, scoring="average_precision",
                         n_repeats=10, random_state=SEED, n_jobs=1)
            for f, mean, std in zip(FEATURES, pi.importances_mean, pi.importances_std):
                importance_rows.append({"split": split_name, "model": model_name,
                                        "feature": f, "importance_mean": mean,
                                        "importance_std": std})

            sizes = ([50, 100, 200, 400, 600] if model_name == "Random Forest"
                     else [50, 100, 150, 250, 400, 600])
            max_n = int(tuned.named_steps["model"].get_params()["n_estimators"])
            sizes = sorted(set([n for n in sizes if n <= max_n] + [max_n]))
            progress_train, progress_test = [], []
            for n in sizes:
                candidate = clone(tuned)
                candidate.set_params(model__n_estimators=n)
                candidate.fit(Xtr, ytr)
                progress_train.append(average_precision_score(ytr, candidate.predict_proba(Xtr)[:,1]))
                progress_test.append(average_precision_score(yte, candidate.predict_proba(Xte)[:,1]))
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(sizes, progress_train, marker="o", label="Training PR-AUC")
            ax.plot(sizes, progress_test, marker="o", label="Holdout PR-AUC")
            ax.set(xlabel="Number of trees", ylabel="Average precision (PR-AUC)",
                   title=f"{model_name} tree-count progress — {split_name}")
            ax.legend(); fig.tight_layout()
            fig.savefig(out / f"progress_{model_name.lower().replace(' ','_')}_{split_name.replace(':','-')}.png", dpi=160)
            plt.close(fig)

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(out / "metrics.csv", index=False)
    imp = pd.DataFrame(importance_rows)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    for split_name in ["80:20", "70:30"]:
        for model_name in ["Random Forest", "XGBoost"]:
            sub = imp[(imp.split == split_name) & (imp.model == model_name)].sort_values("importance_mean")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.barh(sub.feature, sub.importance_mean, xerr=sub.importance_std)
            ax.set(title=f"Holdout permutation importance — {model_name}, {split_name}",
                   xlabel="Decrease in average precision when permuted")
            fig.tight_layout()
            fig.savefig(out / f"importance_{model_name.lower().replace(' ','_')}_{split_name.replace(':','-')}.png", dpi=160)
            plt.close(fig)

    pd.set_option("display.max_columns", None)
    print("\nCLEANING COUNTS")
    print(pd.Series(repairs).to_string())
    print("\nCLASS COUNTS")
    print(y.value_counts().sort_index().rename(index={0:"No diabetes",1:"Diabetes"}).to_string())
    print("\nMETRICS (test-set figures; threshold=0.50)")
    print(metrics.drop(columns=["best_params"], errors="ignore").round(4).to_string(index=False))
    print("\nBEST PARAMETERS")
    print(metrics.loc[metrics.version == "tuned", ["split","model","best_params"]].to_string(index=False))
    print("\nTop permutation importance by split/model")
    print(imp.sort_values(["split","model","importance_mean"], ascending=[True,True,False])
             .groupby(["split","model"]).head(8).to_string(index=False))
    print(f"\nAll outputs saved to: {out.resolve()}")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
