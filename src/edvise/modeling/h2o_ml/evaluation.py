import typing as t
import logging
from dataclasses import dataclass

import tempfile
import mlflow

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    log_loss,
)
from sklearn.calibration import calibration_curve
import h2o
from h2o.automl import H2OAutoML
from h2o.frame import H2OFrame
from h2o.estimators.estimator_base import H2OEstimator

from . import training
from . import utils
from . import imputation
from . import calibration
from . import inference

LOGGER = logging.getLogger(__name__)


PosLabelType = t.Union[bool, str]
ClassificationThresholdStrategy = utils.ClassificationThresholdStrategy

H2O_FRAMEWORK_DISPLAY_NAMES = {
    "GBM": "Boosted Decision Trees (GBM)",
    "XGBoost": "Boosted Decision Trees (XGBoost)",
    "DRF": "Random Forest (DRF)",
    "XRT": "Random Forest (XRT)",
    "GLM": "Linear Model (GLM)",
}

CLASSIFICATION_THRESHOLD_GRID_STEP = utils.CLASSIFICATION_THRESHOLD_GRID_STEP
DEFAULT_CLASSIFICATION_THRESHOLD = utils.DEFAULT_CLASSIFICATION_THRESHOLD
DEFAULT_CLASSIFICATION_THRESHOLD_MIN_CLASS_COUNT = (
    utils.DEFAULT_CLASSIFICATION_THRESHOLD_MIN_CLASS_COUNT
)


@dataclass(frozen=True)
class ThresholdSelectionResult:
    """Resolved classification cutoff and how it was chosen."""

    threshold: float
    strategy: ClassificationThresholdStrategy
    selection_split: t.Optional[str] = None
    youden_j: t.Optional[float] = None
    tpr: t.Optional[float] = None
    fpr: t.Optional[float] = None
    fallback_reason: t.Optional[str] = None
    n_positives: t.Optional[int] = None
    n_negatives: t.Optional[int] = None


def _tpr_fpr_at_threshold(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    sample_weight: t.Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """Compute TPR and FPR for a single probability cutoff."""
    y_true_bin = np.asarray(y_true_bin).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    w: t.Optional[np.ndarray] = None
    if sample_weight is not None:
        w = np.nan_to_num(np.asarray(sample_weight, dtype=float).ravel(), nan=0.0)
        if len(w) != len(y_true_bin):
            raise ValueError("sample_weight must match y_true_bin length")

    tn, fp, fn, tp = confusion_matrix(
        y_true_bin, y_pred, labels=[0, 1], sample_weight=w
    ).ravel()

    tpr = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return tpr, fpr


def select_classification_threshold(
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    *,
    strategy: ClassificationThresholdStrategy = "fixed",
    fallback_threshold: float = 0.5,
    sample_weight: t.Optional[np.ndarray] = None,
    grid_step: float = CLASSIFICATION_THRESHOLD_GRID_STEP,
    selection_split: str = "validate",
    min_class_count: int = DEFAULT_CLASSIFICATION_THRESHOLD_MIN_CLASS_COUNT,
) -> ThresholdSelectionResult:
    """
    Resolve a classification threshold.

    ``fixed`` returns ``fallback_threshold``.
    ``youden_j`` searches multiples of ``grid_step`` on the provided labels/scores
    and picks the cutoff maximizing Youden's J (TPR - FPR). Ties prefer the
    threshold closest to 0.5, then the lower threshold (higher recall).
    If either class has fewer than ``min_class_count`` examples, falls back to
    ``fallback_threshold`` (avoids unstable Youden-J on thin validation sets).
    """
    if strategy == "fixed":
        return ThresholdSelectionResult(
            threshold=float(fallback_threshold),
            strategy="fixed",
        )

    if strategy not in utils.VALID_CLASSIFICATION_THRESHOLD_STRATEGIES:
        raise ValueError(
            f"Unknown classification_threshold_strategy={strategy!r}; "
            "expected 'fixed' or 'youden_j'"
        )

    if min_class_count < 1:
        raise ValueError(
            f"min_class_count must be >= 1; got {min_class_count}"
        )

    y_true_bin = np.asarray(y_true_bin).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    if y_true_bin.size == 0 or y_prob.size == 0:
        LOGGER.warning(
            "Youden-J threshold selection fell back to %s: empty validation arrays",
            fallback_threshold,
        )
        return ThresholdSelectionResult(
            threshold=float(fallback_threshold),
            strategy="youden_j",
            selection_split=selection_split,
            fallback_reason="empty_arrays",
            n_positives=0,
            n_negatives=0,
        )

    if y_true_bin.size != y_prob.size:
        raise ValueError("y_true_bin and y_prob must have the same length")

    n_positives = int(np.sum(y_true_bin == 1))
    n_negatives = int(np.sum(y_true_bin == 0))

    if np.unique(y_true_bin).size < 2:
        LOGGER.warning(
            "Youden-J threshold selection fell back to %s: "
            "validation labels lack both classes (positives=%d, negatives=%d)",
            fallback_threshold,
            n_positives,
            n_negatives,
        )
        return ThresholdSelectionResult(
            threshold=float(fallback_threshold),
            strategy="youden_j",
            selection_split=selection_split,
            fallback_reason="insufficient_label_diversity",
            n_positives=n_positives,
            n_negatives=n_negatives,
        )

    if n_positives < min_class_count or n_negatives < min_class_count:
        LOGGER.warning(
            "Youden-J threshold selection fell back to %s: insufficient class "
            "counts on %s (positives=%d, negatives=%d, min_class_count=%d)",
            fallback_threshold,
            selection_split,
            n_positives,
            n_negatives,
            min_class_count,
        )
        return ThresholdSelectionResult(
            threshold=float(fallback_threshold),
            strategy="youden_j",
            selection_split=selection_split,
            fallback_reason="insufficient_class_count",
            n_positives=n_positives,
            n_negatives=n_negatives,
        )

    if not np.isfinite(y_prob).all():
        LOGGER.warning(
            "Youden-J threshold selection fell back to %s: non-finite probabilities",
            fallback_threshold,
        )
        return ThresholdSelectionResult(
            threshold=float(fallback_threshold),
            strategy="youden_j",
            selection_split=selection_split,
            fallback_reason="non_finite_probabilities",
            n_positives=n_positives,
            n_negatives=n_negatives,
        )

    thresholds = np.round(
        np.arange(0.0, 1.0 + (grid_step / 2.0), grid_step),
        decimals=10,
    )

    best_threshold = float(fallback_threshold)
    best_j = float("-inf")
    best_tpr = 0.0
    best_fpr = 0.0
    best_dist_to_half = float("inf")

    for thr in thresholds:
        thr_f = float(thr)
        tpr, fpr = _tpr_fpr_at_threshold(
            y_true_bin, y_prob, thr_f, sample_weight=sample_weight
        )
        j = tpr - fpr
        dist_to_half = abs(thr_f - DEFAULT_CLASSIFICATION_THRESHOLD)
        # Maximize J; break ties toward 0.5, then toward lower threshold (more recall).
        is_better = j > best_j or (
            np.isclose(j, best_j)
            and (
                dist_to_half < best_dist_to_half
                or (
                    np.isclose(dist_to_half, best_dist_to_half)
                    and thr_f < best_threshold
                )
            )
        )
        if is_better:
            best_j = float(j)
            best_threshold = thr_f
            best_tpr = float(tpr)
            best_fpr = float(fpr)
            best_dist_to_half = dist_to_half

    LOGGER.info(
        "Selected classification_threshold=%.2f via youden_j on %s "
        "(J=%.4f, TPR=%.4f, FPR=%.4f; positives=%d, negatives=%d)",
        best_threshold,
        selection_split,
        best_j,
        best_tpr,
        best_fpr,
        n_positives,
        n_negatives,
    )
    return ThresholdSelectionResult(
        threshold=best_threshold,
        strategy="youden_j",
        selection_split=selection_split,
        youden_j=best_j,
        tpr=best_tpr,
        fpr=best_fpr,
        n_positives=n_positives,
        n_negatives=n_negatives,
    )


def _metrics_from_predictions(
    *,
    label: str,
    y_true_bin: np.ndarray,
    y_prob: np.ndarray,
    classification_threshold: float,
    sample_weight: t.Optional[np.ndarray],
) -> dict[str, float]:
    y_pred = (y_prob >= classification_threshold).astype(int)
    w = sample_weight

    acc = accuracy_score(y_true_bin, y_pred, sample_weight=w)
    prec = precision_score(y_true_bin, y_pred, sample_weight=w, zero_division=0)
    rec = recall_score(y_true_bin, y_pred, sample_weight=w)
    f1 = f1_score(y_true_bin, y_pred, sample_weight=w)
    auc = roc_auc_score(y_true_bin, y_prob, sample_weight=w)
    ll = log_loss(y_true_bin, y_prob, sample_weight=w, labels=[0, 1])

    tn, fp, fn, tp = confusion_matrix(
        y_true_bin, y_pred, labels=[0, 1], sample_weight=w
    ).ravel()

    return {
        f"{label}_threshold": float(classification_threshold),
        f"{label}_precision": float(prec),
        f"{label}_recall": float(rec),
        f"{label}_accuracy": float(acc),
        f"{label}_f1": float(f1),
        f"{label}_roc_auc": float(auc),
        f"{label}_log_loss": float(ll),
        f"{label}_true_positives": float(tp),
        f"{label}_true_negatives": float(tn),
        f"{label}_false_positives": float(fp),
        f"{label}_false_negatives": float(fn),
    }


def get_metrics_fixed_threshold_all_splits(
    model: H2OEstimator,
    train: h2o.H2OFrame,
    valid: h2o.H2OFrame,
    test: h2o.H2OFrame,
    target_col: str,
    pos_label: PosLabelType,
    classification_threshold: float = 0.5,
    classification_threshold_strategy: ClassificationThresholdStrategy = "fixed",
    classification_threshold_min_class_count: int = (
        DEFAULT_CLASSIFICATION_THRESHOLD_MIN_CLASS_COUNT
    ),
    sample_weight_col: t.Optional[str] = None,
    calibrator: t.Optional[calibration.SklearnCalibratorWrapper] = None,
) -> tuple[t.Dict[str, float], dict, ThresholdSelectionResult]:
    """
    Compute metrics for all splits at one resolved classification threshold.

    When ``classification_threshold_strategy='youden_j'``, the cutoff is selected
    from calibrated (if provided) validation probabilities, then applied unchanged
    to train/validate/test. Falls back to ``classification_threshold`` when either
    validation class has fewer than ``classification_threshold_min_class_count``
    examples. AUC and log loss remain threshold-independent.
    """

    def _predict_split(frame: H2OFrame) -> dict:
        preds = model.predict(frame)
        prob_col = utils._pick_pos_prob_column(preds, pos_label)

        df = utils._to_pandas(frame)
        y_true = df[target_col].to_numpy()
        y_prob_raw = utils._to_pandas(preds[prob_col]).to_numpy().reshape(-1)

        y_prob = (
            calibrator.transform(y_prob_raw) if calibrator is not None else y_prob_raw
        )

        w = None
        if sample_weight_col and sample_weight_col in df.columns:
            w = df[sample_weight_col].astype(float).fillna(0.0).to_numpy()

        y_true_bin = utils._binarize_targets(y_true, pos_label)
        return {
            "y_true_bin": np.array(y_true_bin),
            "y_prob_raw": np.array(y_prob_raw),
            "y_prob": np.array(y_prob),
            "weights": np.array(w) if w is not None else None,
        }

    preds_train = _predict_split(train)
    preds_val = _predict_split(valid)
    preds_test = _predict_split(test)

    threshold_selection = select_classification_threshold(
        preds_val["y_true_bin"],
        preds_val["y_prob"],
        strategy=classification_threshold_strategy,
        fallback_threshold=classification_threshold,
        sample_weight=preds_val["weights"],
        selection_split="validate",
        min_class_count=classification_threshold_min_class_count,
    )
    resolved_threshold = threshold_selection.threshold

    metrics_train = _metrics_from_predictions(
        label="train",
        y_true_bin=preds_train["y_true_bin"],
        y_prob=preds_train["y_prob"],
        classification_threshold=resolved_threshold,
        sample_weight=preds_train["weights"],
    )
    metrics_val = _metrics_from_predictions(
        label="validate",
        y_true_bin=preds_val["y_true_bin"],
        y_prob=preds_val["y_prob"],
        classification_threshold=resolved_threshold,
        sample_weight=preds_val["weights"],
    )
    metrics_test = _metrics_from_predictions(
        label="test",
        y_true_bin=preds_test["y_true_bin"],
        y_prob=preds_test["y_prob"],
        classification_threshold=resolved_threshold,
        sample_weight=preds_test["weights"],
    )

    out = {"model_id": model.model_id, **metrics_train, **metrics_val, **metrics_test}
    return (
        out,
        {"train": preds_train, "validate": preds_val, "test": preds_test},
        threshold_selection,
    )


def generate_all_classification_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    *,
    prefix: str = "test",
    sample_weights: t.Optional[np.ndarray] = None,
) -> None:
    """
    Generates and logs classification plots to MLflow as figures.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted class labels
        y_proba: Predicted probabilities for the positive class
        prefix: Prefix for plot file names (e.g., "train", "test", "val")
    """
    plot_fns = {
        "confusion_matrix": (
            lambda yt, yp: create_confusion_matrix_plot(yt, yp, sample_weights),
            y_pred,
        ),
        "roc_curve": (
            lambda yt, pp: create_roc_curve_plot(yt, pp, sample_weights),
            y_proba,
        ),
        "precision_recall": (
            lambda yt, pp: create_precision_recall_curve_plot(yt, pp, sample_weights),
            y_proba,
        ),
        "calibration_curve": (
            lambda yt, pp: create_calibration_curve_plot(yt, pp),
            y_proba,
        ),
    }
    for name, (plot_fn, values) in plot_fns.items():
        fig = plot_fn(y_true, values)
        mlflow.log_figure(fig, f"{prefix}_{name}.png")


def _get_data_run_id(automl_experiment_id: str, data_runname: str) -> str:
    run_df = mlflow.search_runs(
        experiment_ids=[automl_experiment_id], output_format="pandas"
    )
    assert isinstance(run_df, pd.DataFrame)
    # pick the most recent run with this name
    matches = run_df[run_df["tags.mlflow.runName"] == data_runname]
    if matches.empty:
        raise RuntimeError(
            f"No run found with runName={data_runname!r} in experiment {automl_experiment_id}"
        )
    data_run_id = matches.sort_values("start_time", ascending=False).iloc[0]["run_id"]
    return str(data_run_id)


def extract_training_data_from_model(
    automl_experiment_id: str,
    data_runname: str = "H2O AutoML Experiment Summary and Storage",
) -> pd.DataFrame:
    """
    Load the concatenated train/val/test dataset logged by the summary run.
    (Fetches a single file to avoid slow folder listings.)
    """
    data_run_id = _get_data_run_id(automl_experiment_id, data_runname)

    with tempfile.TemporaryDirectory() as tmpdir:
        parquet_fp = mlflow.artifacts.download_artifacts(
            run_id=data_run_id,
            artifact_path="inputs/full_dataset.parquet",
            dst_path=tmpdir,
        )
        return pd.read_parquet(parquet_fp)


def extract_number_of_runs_from_model_training(
    automl_experiment_id: str,
    data_runname: str = "H2O AutoML Experiment Summary and Storage",
) -> int:
    """
    Count rows in h2o_leaderboard.csv (logged by the summary run).
    (Fetches a single file to avoid slow folder listings.)
    """
    data_run_id = _get_data_run_id(automl_experiment_id, data_runname)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_fp = mlflow.artifacts.download_artifacts(
            run_id=data_run_id,
            artifact_path="leaderboard/h2o_leaderboard.csv",
            dst_path=tmpdir,
        )
        df_leaderboard = pd.read_csv(csv_fp)
        return int(df_leaderboard.shape[0])


############
## PLOTS! ##
############


def create_and_log_h2o_model_comparison(
    aml: H2OAutoML,
    artifact_path: str = "model_comparison.png",
) -> pd.DataFrame:
    """
    Plots best (lowest) logloss per framework using AutoML leaderboard metrics,
    logs the figure to MLflow, and returns the compact DataFrame used for plotting.
    """
    included_frameworks = set(training.VALID_H2O_FRAMEWORKS)

    lb = utils._to_pandas(aml.leaderboard)

    # Ensure there's a 'framework' column
    if "algo" in lb.columns:
        df = lb.rename(columns={"algo": "framework"})
    else:
        df = lb.copy()
        # infer framework by splitting model_id at '_' and taking first token
        df["framework"] = df["model_id"].str.split("_").str[0]

    # Keep only frameworks we trained with
    df = df.loc[
        df["framework"].isin(included_frameworks), ["framework", "logloss"]
    ].dropna()

    # Best (lowest) per family, sorted low→high
    best = (
        df.sort_values("logloss", ascending=True)
        .drop_duplicates(subset=["framework"], keep="first")
        .sort_values("logloss", ascending=True)
        .reset_index(drop=True)
    )

    best["framework_display"] = (
        best["framework"].map(H2O_FRAMEWORK_DISPLAY_NAMES).fillna(best["framework"])
    )

    # Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(best["framework_display"], best["logloss"])

    if len(bars):
        bars[0].set_alpha(1.0)
        for b in bars[1:]:
            b.set_alpha(0.5)
        for i, b in enumerate(bars):
            ax.text(
                b.get_width() * 0.98,
                b.get_y() + b.get_height() / 2,
                f"{best['logloss'].iloc[i]:.4f}",
                va="center",
                ha="right",
            )

    ax.set_xlabel("log_loss")
    ax.set_xlim(left=0)
    ax.invert_yaxis()
    plt.subplots_adjust(left=0.35)
    plt.tight_layout()

    if mlflow.active_run():
        mlflow.log_figure(fig, artifact_path)

    plt.close(fig)
    return best


def create_confusion_matrix_plot(y_true, y_pred, sample_weights=None):
    labels = [0, 1]
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
        normalize="true",
        sample_weight=sample_weights,
    )

    fig = plt.figure(figsize=(11, 6.5), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 2.0, 1.2], wspace=0.18)

    axL = fig.add_subplot(gs[0, 0])
    axL.axis("off")
    ax = fig.add_subplot(gs[0, 1])
    axR = fig.add_subplot(gs[0, 2])
    axR.axis("off")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)

    # Hide default annotations
    for txt in ax.texts:
        txt.set_visible(False)

    # Custom cell values (tie-break matches your old logic: 0.50 -> white)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color=("white" if v >= 0.5 else "black"),
                fontsize=12,
                fontweight="bold",
            )

    green, red = "#2ca02c", "#d62728"

    axL.text(
        1.0,
        0.75,
        "True Negatives\nDoes Not Need Support;\nCorrectly Classified",
        ha="right",
        va="center",
        color=green,
        fontsize=12,
        fontweight="bold",
    )
    axL.text(
        1.0,
        0.25,
        "False Negatives\nNeeds Support;\nIncorrectly Classified",
        ha="right",
        va="center",
        color=red,
        fontsize=12,
        fontweight="bold",
    )

    axR.text(
        0.0,
        0.75,
        "False Positives\nDoes NOT Need Support;\nIncorrectly Classified",
        ha="left",
        va="center",
        color=red,
        fontsize=12,
        fontweight="bold",
    )
    axR.text(
        0.0,
        0.25,
        "True Positives\nNeeds Support;\nCorrectly Classified",
        ha="left",
        va="center",
        color=green,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_aspect("equal", adjustable="box")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.06)

    plt.close(fig)
    return fig


def create_roc_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    sample_weights: t.Optional[np.ndarray] = None,
) -> plt.Figure:
    fpr, tpr, _ = roc_curve(y_true, y_proba, sample_weight=sample_weights)
    auc_score = roc_auc_score(y_true, y_proba, sample_weight=sample_weights)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.2f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    plt.close(fig)
    return fig


def create_precision_recall_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    sample_weights: t.Optional[np.ndarray] = None,
) -> plt.Figure:
    precision, recall, _ = precision_recall_curve(
        y_true, y_proba, sample_weight=sample_weights
    )
    ap_score = average_precision_score(y_true, y_proba, sample_weight=sample_weights)

    fig, ax = plt.subplots()
    ax.plot(recall, precision, label=f"Precision-Recall (AP = {ap_score:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    plt.close(fig)
    return fig


def create_calibration_curve_plot(
    y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10
) -> plt.Figure:
    # Compute calibration curve
    prob_true, prob_pred = calibration_curve(
        y_true, y_proba, n_bins=n_bins, strategy="quantile"
    )

    # Create the plot
    fig, ax = plt.subplots()
    ax.plot(prob_pred, prob_true, marker="o", label="Model Calibration")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")

    # Labels and legend
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend()
    plt.close(fig)
    return fig


def build_roc_curve_table(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    decimals: int = 4,
) -> pd.DataFrame:
    """
    Build the training ROC curve table used by the webapp.

    Scores and thresholds are rounded to the same precision before comparison so a
    score cannot fail a threshold derived from itself (e.g. 0.12345 >= 0.1235).
    """
    y_true = np.asarray(y_true)
    y_scores = np.round(np.asarray(y_scores, dtype=float), decimals)
    thresholds = np.unique(y_scores)[::-1]

    pos = y_true == 1
    neg = y_true == 0
    p_count = int(np.sum(pos))
    n_count = int(np.sum(neg))

    rows = []
    for thresh in thresholds:
        pred_pos = y_scores >= thresh
        tp = int(np.sum(pred_pos & pos))
        fp = int(np.sum(pred_pos & neg))
        tn = int(np.sum(~pred_pos & neg))
        fn = int(np.sum(~pred_pos & pos))
        rows.append(
            {
                "threshold": float(thresh),
                "true_positive_rate": round(tp / p_count, decimals) if p_count else 0.0,
                "false_positive_rate": round(fp / n_count, decimals)
                if n_count
                else 0.0,
                "true_positive": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
            }
        )
    return pd.DataFrame(rows)


def log_roc_table(
    institution_id: str,
    *,
    automl_run_id: str,
    catalog: str = "staging_sst_01",
    target_col: str = "target",
    modeling_df: pd.DataFrame,
    split_col: t.Optional[str] = None,
) -> None:
    """
    Computes and saves an ROC curve table (FPR, TPR, threshold, etc.) for a given H2O model run
    by reloading the test dataset and the trained model.

    Args:
        institution_id (str): Institution ID prefix for table name.
        automl_experiment_id (str): MLflow run ID of the trained model.
        experiment_id
        catalog (str): Destination catalog/schema for the ROC curve table.
    """
    try:
        from databricks.connect import DatabricksSession

        spark = DatabricksSession.builder.getOrCreate()
    except Exception:
        print("⚠️ Databricks Connect failed. Falling back to local Spark.")
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder.master("local[*]").appName("Fallback").getOrCreate()
        )

    split_col = split_col or "split"

    table_path = f"{catalog}.{institution_id}_silver.training_{automl_run_id}_roc_curve"

    try:
        df = modeling_df
        test_df = df[df[split_col] == "test"].copy()

        # Load and transform using sklearn imputer
        test_df = imputation.SklearnImputerWrapper.load_and_transform(
            test_df,
            run_id=automl_run_id,
        )

        # Load model + features
        model = utils.load_h2o_model(automl_run_id)
        feature_names: t.List[str] = inference.get_h2o_used_features(model)

        # Prepare inputs for ROC
        y_true = test_df[target_col].values
        X_test = test_df[feature_names]
        _, y_scores = inference.predict_h2o(
            X_test,
            model=model,
        )

        roc_df = build_roc_curve_table(y_true, y_scores)
        spark_df = spark.createDataFrame(roc_df)
        spark_df.write.mode("overwrite").saveAsTable(table_path)
        logging.info(
            "ROC table written to table '%s' for run_id=%s", table_path, automl_run_id
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to log ROC table for run {automl_run_id}: {e}"
        ) from e
