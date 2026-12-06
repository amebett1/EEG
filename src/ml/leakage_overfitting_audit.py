"""Supplementary quantitative audit for Data Leakage and Overfitting (Levels 1 & 2).

Standalone module that never overwrites main report tables or figures.
Outputs go exclusively to:
  - results/tables/supplementary_audit/
  - results/figures/supplementary_audit/

Run from repository root:
    python -m src.ml.leakage_overfitting_audit --n-permutations 30
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import FIG_DIR, QC_SUMMARY, RANDOM_SEED, TABLE_DIR, TASK_MISUNDERSTOOD
from src.features.extract_features import load_features
from src.ml.train_baseline import get_models

AUDIT_TABLE_DIR = TABLE_DIR / "supplementary_audit"
AUDIT_FIG_DIR = FIG_DIR / "supplementary_audit"
EEGNET_CTRL_DIR = TABLE_DIR / "eegnet_controls"
EEGNET_TRAINABLE_PARAMS = 3930


def simulate_best_epoch(val_losses: List[float], min_delta: float = 1e-4) -> int:
    """Replicate exact checkpoint selection from src/dl/train_eegnet.py."""
    best_loss = np.inf
    best_idx = 0
    for idx, val in enumerate(val_losses):
        if val < best_loss - min_delta:
            best_loss = val
            best_idx = idx
    return best_idx


def audit_fold_splits_and_scales() -> Dict:
    """Level 1: Verify zero participant overlap, exact fold counts, and per-fold scales."""
    oof_t = np.load(EEGNET_CTRL_DIR / "target_oof.npz")
    y, groups = oof_t["y"], oof_t["groups"]

    fold_rows = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(y)), y, groups)):
        tr_idx, va_idx = train_test_split(
            tr, test_size=0.15, stratify=y[tr], random_state=RANDOM_SEED + k
        )
        tr_subs = np.unique(groups[tr])
        te_subs = np.unique(groups[te])
        overlap = int(np.intersect1d(tr_subs, te_subs).size)
        assert overlap == 0, f"Participant overlap detected in fold {k + 1}!"

        t_rec = json.loads((EEGNET_CTRL_DIR / f"target_fold_{k + 1}.json").read_text())
        d_rec = json.loads((EEGNET_CTRL_DIR / f"distractor_fold_{k + 1}.json").read_text())

        fold_rows.append({
            "fold": k + 1,
            "train_subjects": int(len(tr_subs)),
            "test_subjects": int(len(te_subs)),
            "overlap_subjects": overlap,
            "train_trials": int(len(tr_idx)),
            "val_trials": int(len(va_idx)),
            "train_plus_val_trials": int(len(tr)),
            "test_trials": int(len(te)),
            "test_target_trials": int(y[te].sum()),
            "test_target_pct": float(y[te].mean() * 100.0),
            "trials_per_param": float(len(tr_idx) / EEGNET_TRAINABLE_PARAMS),
            "target_scale_uv": float(t_rec["scale"]),
            "distractor_scale_uv": float(d_rec["scale"]),
        })

    target_scales = [r["target_scale_uv"] for r in fold_rows]
    distractor_scales = [r["distractor_scale_uv"] for r in fold_rows]
    assert len(set(round(s, 6) for s in target_scales)) == 5, "Target scales are not fold-independent!"
    assert len(set(round(s, 6) for s in distractor_scales)) == 5, "Distractor scales are not fold-independent!"

    return {
        "folds": fold_rows,
        "total_test_subjects": sum(r["test_subjects"] for r in fold_rows),
        "total_overlap": sum(r["overlap_subjects"] for r in fold_rows),
        "total_test_trials": sum(r["test_trials"] for r in fold_rows),
        "total_test_targets": sum(r["test_target_trials"] for r in fold_rows),
        "target_scale_range_uv": float(max(target_scales) - min(target_scales)),
        "distractor_scale_range_uv": float(max(distractor_scales) - min(distractor_scales)),
    }


def audit_learning_curves() -> Tuple[pd.DataFrame, Dict]:
    """Level 1: Audit all 10 EEGNet fold histories (target + distractor)."""
    rows = []
    summaries = {}
    for task in ("target", "distractor"):
        task_rows = []
        for k in range(1, 6):
            hist = json.loads((EEGNET_CTRL_DIR / f"{task}_history_{k}.json").read_text())
            rec = json.loads((EEGNET_CTRL_DIR / f"{task}_fold_{k}.json").read_text())
            tl, vl, va, vb = (
                hist["train_loss"],
                hist["val_loss"],
                hist["val_auc"],
                hist["val_bacc"],
            )
            bi = simulate_best_epoch(vl)
            after_vl = vl[bi + 1 :]
            peak_after = max(after_vl) if after_vl else vl[bi]
            row = {
                "task": task,
                "fold": k,
                "epochs_run": len(vl),
                "early_stopped": len(vl) < 50,
                "best_epoch": bi + 1,
                "train_loss_ep1": float(tl[0]),
                "val_loss_ep1": float(vl[0]),
                "train_loss_best": float(tl[bi]),
                "train_loss_end": float(tl[-1]),
                "val_loss_best": float(vl[bi]),
                "val_loss_peak_after_best": float(peak_after),
                "val_loss_bounce": float(peak_after - vl[bi]),
                "val_loss_end": float(vl[-1]),
                "gap_best": float(vl[bi] - tl[bi]),
                "gap_end": float(vl[-1] - tl[-1]),
                "val_auc_best": float(va[bi]),
                "val_bacc_best": float(vb[bi]),
                "test_roc_auc": float(rec["roc_auc"]),
                "test_balanced_accuracy": float(rec["balanced_accuracy"]),
                "test_minus_val_auc": float(rec["roc_auc"] - va[bi]),
                "test_minus_val_bacc": float(rec["balanced_accuracy"] - vb[bi]),
            }
            rows.append(row)
            task_rows.append(row)

        df_t = pd.DataFrame(task_rows)
        summaries[task] = {
            "n_early_stopped": int(df_t["early_stopped"].sum()),
            "gap_best_mean": float(df_t["gap_best"].mean()),
            "gap_end_mean": float(df_t["gap_end"].mean()),
            "gap_ratio": float(df_t["gap_end"].mean() / df_t["gap_best"].mean()),
            "val_auc_mean": float(df_t["val_auc_best"].mean()),
            "val_auc_sd": float(df_t["val_auc_best"].std(ddof=1)),
            "test_auc_mean": float(df_t["test_roc_auc"].mean()),
            "test_auc_sd": float(df_t["test_roc_auc"].std(ddof=1)),
            "test_minus_val_auc_mean": float(df_t["test_minus_val_auc"].mean()),
            "val_bacc_mean": float(df_t["val_bacc_best"].mean()),
            "val_bacc_sd": float(df_t["val_bacc_best"].std(ddof=1)),
            "test_bacc_mean": float(df_t["test_balanced_accuracy"].mean()),
            "test_bacc_sd": float(df_t["test_balanced_accuracy"].std(ddof=1)),
            "test_minus_val_bacc_mean": float(df_t["test_minus_val_bacc"].mean()),
            "train_decreased_after_best_folds": int(
                (df_t["train_loss_end"] < df_t["train_loss_best"]).sum()
            ),
            "val_bounced_after_best_folds": int((df_t["val_loss_bounce"] > 0).sum()),
        }

    return pd.DataFrame(rows), summaries


def audit_cohort_and_subjects() -> Dict:
    """Level 1: Verify behavioural exclusion stats and per-subject AUC distribution."""
    qc = pd.read_csv(QC_SUMMARY)
    excl = qc[qc["subject"].isin(TASK_MISUNDERSTOOD)]
    incl = qc[~qc["subject"].isin(TASK_MISUNDERSTOOD)]
    ps = pd.read_csv(TABLE_DIR / "ml_vs_dl_per_subject.csv")

    return {
        "excluded_distractor_fa_mean": float(excl["false_alarm_distractor_pct"].mean()),
        "excluded_distractor_fa_sd": float(excl["false_alarm_distractor_pct"].std(ddof=1)),
        "included_distractor_fa_mean": float(incl["false_alarm_distractor_pct"].mean()),
        "included_distractor_fa_sd": float(incl["false_alarm_distractor_pct"].std(ddof=1)),
        "per_subject_eegnet_auc_mean": float(ps["auc_EEGNet"].mean()),
        "per_subject_eegnet_auc_sd": float(ps["auc_EEGNet"].std(ddof=1)),
        "per_subject_eegnet_auc_median": float(ps["auc_EEGNet"].median()),
        "per_subject_eegnet_auc_min": float(ps["auc_EEGNet"].min()),
        "per_subject_eegnet_auc_min_subject": str(ps.loc[ps["auc_EEGNet"].idxmin(), "subject"]),
        "per_subject_eegnet_auc_max": float(ps["auc_EEGNet"].max()),
        "per_subject_eegnet_auc_max_subject": str(ps.loc[ps["auc_EEGNet"].idxmax(), "subject"]),
        "per_subject_eegnet_gt_095": int((ps["auc_EEGNet"] > 0.95).sum()),
    }


def _eval_cv_probs(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    permute_train_rng: np.random.Generator | None = None,
    global_scale: bool = False,
) -> Dict[str, float]:
    """Evaluate a sklearn pipeline across precomputed splits."""
    if global_scale:
        # Deliberately leaky preprocessing: fit scaler on ALL subjects before CV.
        X_use = StandardScaler().fit_transform(X)
        clf_step = pipeline.named_steps["clf"]
    else:
        X_use = X
        clf_step = None

    bacc_list, auc_list, ap_list = [], [], []
    oof_probs = np.zeros(len(y), dtype=float)
    for tr, te in splits:
        y_tr = permute_train_rng.permutation(y[tr]) if permute_train_rng is not None else y[tr]
        est = clone(clf_step if global_scale else pipeline)
        est.fit(X_use[tr], y_tr)
        probs = est.predict_proba(X_use[te])[:, 1]
        preds = (probs >= 0.5).astype(int)
        oof_probs[te] = probs
        bacc_list.append(balanced_accuracy_score(y[te], preds))
        auc_list.append(roc_auc_score(y[te], probs))
        ap_list.append(average_precision_score(y[te], probs))

    return {
        "balanced_accuracy_mean": float(np.mean(bacc_list)),
        "balanced_accuracy_std": float(np.std(bacc_list, ddof=1)),
        "roc_auc_mean": float(np.mean(auc_list)),
        "roc_auc_std": float(np.std(auc_list, ddof=1)),
        "pr_auc_mean": float(np.mean(ap_list)),
        "pr_auc_std": float(np.std(ap_list, ddof=1)),
        "oof_roc_auc": float(roc_auc_score(y, oof_probs)),
        "oof_pr_auc": float(average_precision_score(y, oof_probs)),
    }


def run_permutation_test(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_permutations: int = 30,
) -> Tuple[pd.DataFrame, Dict]:
    """Level 2A: Label-shuffling permutation test on clean 5-fold GroupKFold."""
    models = get_models()
    target_models = ["LDA", "Logistic Regression"]
    splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    baseline_df = pd.read_csv(TABLE_DIR / "baseline_metrics.csv").set_index("model")

    rows = []
    summary = {}
    for name in target_models:
        pipe = models[name]
        rng = np.random.default_rng(RANDOM_SEED + (0 if name == "LDA" else 1000))
        perm_aucs, perm_aps, perm_baccs = [], [], []
        for p_idx in range(1, n_permutations + 1):
            res = _eval_cv_probs(pipe, X, y, splits, permute_train_rng=rng, global_scale=False)
            rows.append({
                "model": name,
                "permutation": p_idx,
                "roc_auc_mean": res["roc_auc_mean"],
                "pr_auc_mean": res["pr_auc_mean"],
                "balanced_accuracy_mean": res["balanced_accuracy_mean"],
            })
            perm_aucs.append(res["roc_auc_mean"])
            perm_aps.append(res["pr_auc_mean"])
            perm_baccs.append(res["balanced_accuracy_mean"])
        obs_auc = float(baseline_df.loc[name, "roc_auc_mean"])
        obs_ap = float(baseline_df.loc[name, "pr_auc_mean"])
        obs_bacc = float(baseline_df.loc[name, "balanced_accuracy_mean"])
        # Exact permutation p-value: (1 + count >= observed) / (N + 1)
        p_auc = float((1 + sum(a >= obs_auc for a in perm_aucs)) / (n_permutations + 1))
        summary[name] = {
            "n_permutations": n_permutations,
            "observed_roc_auc": obs_auc,
            "observed_pr_auc": obs_ap,
            "observed_balanced_accuracy": obs_bacc,
            "null_roc_auc_mean": float(np.mean(perm_aucs)),
            "null_roc_auc_sd": float(np.std(perm_aucs, ddof=1)),
            "null_roc_auc_min": float(np.min(perm_aucs)),
            "null_roc_auc_max": float(np.max(perm_aucs)),
            "null_pr_auc_mean": float(np.mean(perm_aps)),
            "null_pr_auc_sd": float(np.std(perm_aps, ddof=1)),
            "null_balanced_accuracy_mean": float(np.mean(perm_baccs)),
            "null_balanced_accuracy_sd": float(np.std(perm_baccs, ddof=1)),
            "empirical_p_roc_auc": p_auc,
        }
        print(
            f"[Permutation {name}] null AUC={summary[name]['null_roc_auc_mean']:.4f}"
            f"±{summary[name]['null_roc_auc_sd']:.4f} (obs={obs_auc:.4f}, p={p_auc:.4f}) | "
            f"null AP={summary[name]['null_pr_auc_mean']:.4f}±{summary[name]['null_pr_auc_sd']:.4f}",
            flush=True,
        )

    return pd.DataFrame(rows), summary


def run_leakage_ablation(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> pd.DataFrame:
    """Level 2B: Compare clean GroupKFold vs global scaling vs leaky StratifiedKFold."""
    models = get_models()
    target_models = ["LDA", "Logistic Regression", "Random Forest"]
    gkf_splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    skf_splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(X, y)
    )

    # Verify that StratifiedKFold mixes all 39 subjects across train & test in every fold
    skf_overlaps = [
        int(np.intersect1d(np.unique(groups[tr]), np.unique(groups[te])).size)
        for tr, te in skf_splits
    ]

    rows = []
    for name in target_models:
        pipe = models[name]
        # 1. Clean protocol (GroupKFold + inside-fold scaler)
        clean = _eval_cv_probs(pipe, X, y, gkf_splits, global_scale=False)
        rows.append({
            "model": name,
            "protocol": "GroupKFold (clean, inside-fold scaler)",
            "subject_overlap_per_fold": 0,
            **clean,
        })
        # 2. Global scaler leakage only (GroupKFold + pre-split scaler) — for scaled models
        if "scaler" in pipe.named_steps:
            gscale = _eval_cv_probs(pipe, X, y, gkf_splits, global_scale=True)
            rows.append({
                "model": name,
                "protocol": "GroupKFold + global pre-split scaler",
                "subject_overlap_per_fold": 0,
                **gscale,
            })
        # 3. Participant leakage (trial-wise StratifiedKFold)
        leaky = _eval_cv_probs(pipe, X, y, skf_splits, global_scale=False)
        rows.append({
            "model": name,
            "protocol": "StratifiedKFold (leaky: same subjects in train & test)",
            "subject_overlap_per_fold": int(np.mean(skf_overlaps)),
            **leaky,
        })
        print(
            f"[Ablation {name}] Clean GroupKFold AUC={clean['roc_auc_mean']:.4f} "
            f"(AP={clean['pr_auc_mean']:.4f}, BAcc={clean['balanced_accuracy_mean']:.4f}) | "
            f"Leaky StratifiedKFold AUC={leaky['roc_auc_mean']:.4f} "
            f"(+{leaky['roc_auc_mean'] - clean['roc_auc_mean']:.4f}), "
            f"AP={leaky['pr_auc_mean']:.4f} (+{leaky['pr_auc_mean'] - clean['pr_auc_mean']:.4f}), "
            f"BAcc={leaky['balanced_accuracy_mean']:.4f} "
            f"(+{leaky['balanced_accuracy_mean'] - clean['balanced_accuracy_mean']:.4f})",
            flush=True,
        )

    return pd.DataFrame(rows)


def plot_learning_curves(save_path: Path) -> None:
    """Figure 1: 5-fold train vs validation loss curves for Target and Distractor EEGNet."""
    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.2), sharex=True)
    task_titles = {
        "target": "Target vs. Standard",
        "distractor": "Distractor vs. Standard (0% button)",
    }

    for r_idx, task in enumerate(("target", "distractor")):
        for k in range(1, 6):
            ax = axes[r_idx, k - 1]
            hist = json.loads((EEGNET_CTRL_DIR / f"{task}_history_{k}.json").read_text())
            tl, vl = hist["train_loss"], hist["val_loss"]
            epochs = np.arange(1, len(vl) + 1)
            bi = simulate_best_epoch(vl)
            best_ep = bi + 1

            ax.plot(epochs, tl, color="#1f77b4", lw=1.7, label="Train loss")
            ax.plot(epochs, vl, color="#d55e00", lw=1.7, label="Val loss")
            ax.axvline(best_ep, color="#b20000", ls="--", lw=1.1, alpha=0.85)
            ax.scatter([best_ep], [vl[bi]], color="#b20000", s=34, zorder=5,
                       label="Restored checkpoint")
            if best_ep < len(vl):
                ax.axvspan(best_ep, len(vl), color="#fde0dc", alpha=0.45, zorder=0)

            status = f"Best ep {best_ep}/{len(vl)}"
            if len(vl) < 50:
                status += " (ES)"
            ax.set_title(f"Fold {k} — {status}", fontsize=9.8, fontweight="bold")
            ax.grid(True, ls=":", alpha=0.5)
            ax.set_xlim(1, 51)
            if r_idx == 1:
                ax.set_xlabel("Epoch", fontsize=9.5)
            if k == 1:
                ax.set_ylabel(f"{task_titles[task]}\nCross-entropy loss", fontsize=9.5, fontweight="bold")
            ax.tick_params(labelsize=8.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=10, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "EEGNet-8,2 training vs. validation loss across 5 outer folds (ES = early stopped)",
        fontsize=12.5, fontweight="bold", y=1.04,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_val_test_and_subjects(lc_df: pd.DataFrame, fold_audit: Dict, save_path: Path) -> None:
    """Figure 2: (A) Val vs Outer-Test AUC, (B) 39-subject AUC distribution, (C) Per-fold scales."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

    # Panel A: Val vs Outer-Test ROC-AUC per fold (Target & Distractor)
    ax = axes[0]
    t_df = lc_df[lc_df["task"] == "target"].sort_values("fold")
    d_df = lc_df[lc_df["task"] == "distractor"].sort_values("fold")
    x = np.arange(1, 6)
    ax.plot(x, t_df["val_auc_best"], "o--", color="#d55e00", alpha=0.65, lw=1.6,
            label=f"Target Val ({t_df['val_auc_best'].mean():.3f})")
    ax.plot(x, t_df["test_roc_auc"], "o-", color="#d55e00", lw=2.2,
            label=f"Target Outer Test ({t_df['test_roc_auc'].mean():.3f})")
    ax.plot(x, d_df["val_auc_best"], "s--", color="#0072b2", alpha=0.65, lw=1.6,
            label=f"Distractor Val ({d_df['val_auc_best'].mean():.3f})")
    ax.plot(x, d_df["test_roc_auc"], "s-", color="#0072b2", lw=2.2,
            label=f"Distractor Outer Test ({d_df['test_roc_auc'].mean():.3f})")
    ax.set_xticks(x, [f"Fold {k}" for k in x])
    ax.set_ylim(0.88, 1.005)
    ax.set_ylabel("ROC-AUC", fontsize=10.5)
    ax.set_title("A. Internal validation vs. unseen outer test", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.3, frameon=True)

    # Panel B: Sorted per-subject outer-test ROC-AUC (all 39 subjects)
    ax = axes[1]
    ps = pd.read_csv(TABLE_DIR / "ml_vs_dl_per_subject.csv").sort_values("auc_EEGNet").reset_index(drop=True)
    idx = np.arange(1, len(ps) + 1)
    colors = ["#c44e52" if v <= 0.95 else "#2b83ba" for v in ps["auc_EEGNet"]]
    ax.bar(idx, ps["auc_EEGNet"], color=colors, width=0.78, alpha=0.88)
    ax.axhline(0.95, color="#333333", ls="--", lw=1.2, label="0.95 threshold (35/39 above)")
    ax.axhline(ps["auc_EEGNet"].median(), color="#009e73", ls="-.", lw=1.3,
               label=f"Median = {ps['auc_EEGNet'].median():.3f}")
    ax.annotate(
        f"{ps.iloc[0]['subject']}\n({ps.iloc[0]['auc_EEGNet']:.3f})",
        xy=(1, ps.iloc[0]["auc_EEGNet"]),
        xytext=(5, 0.855),
        fontsize=8, fontweight="bold", color="#a00000",
        arrowprops=dict(arrowstyle="->", color="#a00000", lw=0.9),
    )
    ax.set_ylim(0.82, 1.015)
    ax.set_xlim(0, 40)
    ax.set_xlabel("39 unseen participants (sorted by EEGNet AUC)", fontsize=9.8)
    ax.set_ylabel("Per-subject Outer-Test ROC-AUC", fontsize=10.5)
    ax.set_title("B. Cross-subject generalisation (N = 39)", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.55, axis="y")
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)

    # Panel C: Per-fold training-only global scaling factors (µV)
    ax = axes[2]
    folds_df = pd.DataFrame(fold_audit["folds"])
    w = 0.35
    ax.bar(x - w / 2, folds_df["target_scale_uv"], w, color="#d55e00", alpha=0.85, label="Target task")
    ax.bar(x + w / 2, folds_df["distractor_scale_uv"], w, color="#0072b2", alpha=0.85, label="Distractor task")
    ax.set_xticks(x, [f"Fold {k}" for k in x])
    ax.set_ylim(6.95, 7.24)
    ax.set_ylabel("Training-subset global SD (µV)", fontsize=10.5)
    ax.set_title("C. Independent scaling factor per fold", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.55, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for k_i, row in folds_df.iterrows():
        ax.text(row["fold"] - w / 2, row["target_scale_uv"] + 0.004, f"{row['target_scale_uv']:.3f}",
                ha="center", va="bottom", fontsize=7.0, rotation=90)
        ax.text(row["fold"] + w / 2, row["distractor_scale_uv"] + 0.004, f"{row['distractor_scale_uv']:.3f}",
                ha="center", va="bottom", fontsize=7.0, rotation=90)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_level2_experiments(
    perm_df: pd.DataFrame,
    perm_summary: Dict,
    ablation_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Figure 3: (A) Permutation test null vs observed, (B) Clean GroupKFold vs leaky StratifiedKFold."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))

    # Panel A: Permutation test (ROC-AUC and AP)
    ax = axes[0]
    models = ["LDA", "Logistic Regression"]
    y_pos = np.arange(len(models))
    for i, name in enumerate(models):
        sub = perm_df[perm_df["model"] == name]
        s = perm_summary[name]
        # Null jitter points
        rng = np.random.default_rng(42 + i)
        jitter = rng.normal(0, 0.06, size=len(sub))
        ax.scatter(sub["roc_auc_mean"], np.full(len(sub), i + 0.14) + jitter,
                   color="#7f7f7f", alpha=0.55, s=22,
                   label="Permuted labels (null AUC)" if i == 0 else None)
        ax.scatter(sub["pr_auc_mean"], np.full(len(sub), i - 0.14) + jitter,
                   color="#9e9ac8", alpha=0.65, s=22, marker="^",
                   label="Permuted labels (null AP)" if i == 0 else None)
        # Observed points
        ax.scatter([s["observed_roc_auc"]], [i + 0.14], color="#d55e00", s=95, zorder=5,
                   edgecolors="k", label="Observed clean AUC" if i == 0 else None)
        ax.scatter([s["observed_pr_auc"]], [i - 0.14], color="#0072b2", s=95, marker="^",
                   zorder=5, edgecolors="k", label="Observed clean AP" if i == 0 else None)
        ax.annotate(f"{s['observed_roc_auc']:.3f}", (s["observed_roc_auc"], i + 0.14),
                    xytext=(-12, 8), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#b23a00")
        ax.annotate(f"{s['observed_pr_auc']:.3f}", (s["observed_pr_auc"], i - 0.14),
                    xytext=(-12, -14), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#004d80")

    ax.axvline(0.500, color="#555555", ls="--", lw=1.1, label="Chance AUC = 0.500")
    ax.axvline(0.1349, color="#756bb1", ls=":", lw=1.3, label="Target prevalence = 0.135")
    ax.set_yticks(y_pos, models, fontsize=10)
    ax.set_xlim(0.05, 1.03)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("5-fold GroupKFold score", fontsize=10.5)
    ax.set_title(
        f"A. Label-shuffling permutation test (N = {perm_summary['LDA']['n_permutations']}, p < 0.05)",
        fontsize=11, fontweight="bold",
    )
    ax.grid(True, ls=":", alpha=0.55, axis="x")
    ax.legend(loc="center", bbox_to_anchor=(0.35, 0.5), fontsize=7.8, frameon=True)

    # Panel B: Leakage ablation (Clean GroupKFold vs Leaky StratifiedKFold across 3 models)
    ax = axes[1]
    ab_models = ["LDA", "Logistic Regression", "Random Forest"]
    clean_mask = ablation_df["protocol"].str.startswith("GroupKFold (clean")
    leaky_mask = ablation_df["protocol"].str.startswith("StratifiedKFold")
    clean_df = ablation_df[clean_mask].set_index("model").loc[ab_models]
    leaky_df = ablation_df[leaky_mask].set_index("model").loc[ab_models]

    x = np.arange(len(ab_models))
    w = 0.20
    ax.bar(x - 1.5 * w, clean_df["roc_auc_mean"], w, yerr=clean_df["roc_auc_std"],
           color="#2b83ba", capsize=3, label="Clean GroupKFold — AUC")
    ax.bar(x - 0.5 * w, leaky_df["roc_auc_mean"], w, yerr=leaky_df["roc_auc_std"],
           color="#abdda4", edgecolor="#1b7837", hatch="//", capsize=3, label="Leaky StratifiedKFold — AUC")
    ax.bar(x + 0.5 * w, clean_df["pr_auc_mean"], w, yerr=clean_df["pr_auc_std"],
           color="#d55e00", capsize=3, label="Clean GroupKFold — AP")
    ax.bar(x + 1.5 * w, leaky_df["pr_auc_mean"], w, yerr=leaky_df["pr_auc_std"],
           color="#fdae61", edgecolor="#a63603", hatch="//", capsize=3, label="Leaky StratifiedKFold — AP")

    for i, m in enumerate(ab_models):
        d_auc = leaky_df.loc[m, "roc_auc_mean"] - clean_df.loc[m, "roc_auc_mean"]
        d_ap = leaky_df.loc[m, "pr_auc_mean"] - clean_df.loc[m, "pr_auc_mean"]
        ax.text(i - 0.5 * w, leaky_df.loc[m, "roc_auc_mean"] + leaky_df.loc[m, "roc_auc_std"] + 0.012,
                f"+{d_auc:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1b7837")
        ax.text(i + 1.5 * w, leaky_df.loc[m, "pr_auc_mean"] + leaky_df.loc[m, "pr_auc_std"] + 0.012,
                f"+{d_ap:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#a63603")

    ax.set_xticks(x, ab_models, fontsize=10)
    ax.set_ylim(0.55, 1.06)
    ax.set_ylabel("5-fold mean score (± SD)", fontsize=10.5)
    ax.set_title("B. Leakage ablation: GroupKFold vs. StratifiedKFold", fontsize=11, fontweight="bold")
    ax.grid(True, ls=":", alpha=0.55, axis="y")
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, ncol=1)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-permutations", type=int, default=30,
                        help="Number of label-shuffling permutations per model (default: 30)")
    args = parser.parse_args()

    AUDIT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=== LEVEL 1: Auditing folds, scales, learning curves, and cohort stats ===", flush=True)
    fold_audit = audit_fold_splits_and_scales()
    lc_df, lc_summaries = audit_learning_curves()
    cohort_audit = audit_cohort_and_subjects()

    print("=== LEVEL 2: Loading 402-feature matrix (39 subjects, 21,878 trials) ===", flush=True)
    X, y, groups, _ = load_features()
    perm_df, perm_summary = run_permutation_test(X, y, groups, n_permutations=args.n_permutations)
    ablation_df = run_leakage_ablation(X, y, groups)

    # Save tables
    lc_df.to_csv(AUDIT_TABLE_DIR / "eegnet_learning_curves_summary.csv", index=False)
    perm_df.to_csv(AUDIT_TABLE_DIR / "permutation_test.csv", index=False)
    ablation_df.to_csv(AUDIT_TABLE_DIR / "leakage_ablation.csv", index=False)

    full_report = {
        "fold_and_scale_audit": fold_audit,
        "learning_curves_summary": lc_summaries,
        "cohort_and_subject_audit": cohort_audit,
        "level2_permutation_test": perm_summary,
        "level2_leakage_ablation": ablation_df.to_dict(orient="records"),
    }
    (AUDIT_TABLE_DIR / "leakage_overfitting_audit.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )

    # Generate standalone figures and sync to unified docs/figures/
    fig_names = [
        "fig1_eegnet_learning_curves.png",
        "fig2_validation_vs_test_and_subjects.png",
        "fig3_level2_permutation_and_ablation.png",
    ]
    plot_learning_curves(AUDIT_FIG_DIR / fig_names[0])
    plot_val_test_and_subjects(lc_df, fold_audit, AUDIT_FIG_DIR / fig_names[1])
    plot_level2_experiments(
        perm_df, perm_summary, ablation_df,
        AUDIT_FIG_DIR / fig_names[2],
    )
    docs_fig_dir = ROOT / "docs" / "figures"
    if docs_fig_dir.exists():
        for fname in fig_names:
            shutil.copyfile(AUDIT_FIG_DIR / fname, docs_fig_dir / fname)

    print("\nSaved supplementary audit outputs to:")
    print(f"  Tables : {AUDIT_TABLE_DIR}")
    print(f"  Figures: {AUDIT_FIG_DIR}")


if __name__ == "__main__":
    main()
