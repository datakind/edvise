from enum import Enum
import typing as t
from dataclasses import dataclass
import logging
import pandas as pd
import numpy as np
import mlflow
import tempfile
import os
import sys

# Go up 3 levels from the current file's directory to reach repo root
script_dir = os.getcwd()
repo_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
src_path = os.path.join(repo_root, "src")

if os.path.isdir(src_path) and src_path not in sys.path:
    sys.path.insert(0, src_path)

# Debug info
print("Script dir:", script_dir)
print("Repo root:", repo_root)
print("src_path:", src_path)
print("sys.path:", sys.path)

import h2o
from h2o.estimators.estimator_base import H2OEstimator

from edvise import modeling, dataio
from edvise.feature_generation.cip_columns import program_of_study_one_hot_cols
from edvise.modeling.h2o_ml import utils as h2o_utils
from edvise.modeling import drift_detection, inference


def _backfill_missing_program_one_hot_cols(
    df: pd.DataFrame,
    expected_features: t.Sequence[str] | None,
) -> pd.DataFrame:
    """Backfill training-time program-of-study one-hot columns absent in inference data."""
    if not expected_features:
        return df
    missing = [
        col
        for col in program_of_study_one_hot_cols(expected_features)
        if col not in df.columns
    ]
    if not missing:
        return df
    logging.info(
        "Backfilling %d missing program-of-study one-hot columns with False for inference: %s",
        len(missing),
        missing,
    )
    filler = pd.DataFrame(
        {col: pd.Series(False, index=df.index, dtype="boolean") for col in missing},
        index=df.index,
    )
    return pd.concat([df, filler], axis=1)


class RunType(str, Enum):
    TRAIN = "train"
    PREDICT = "predict"


@dataclass
class PredConfig:
    model_run_id: str
    experiment_id: str | None
    split_col: str | None
    student_id_col: str
    pos_label: str | bool
    min_prob_pos_label: float
    background_data_sample: int
    cfg_inference_params: dict | None
    random_state: int
    classification_threshold: float = 0.5
    schema_type: str | None = None


@dataclass
class PredPaths:
    features_table_path: str | None = None


@dataclass
class PredOutputs:
    top_features_result: pd.DataFrame
    shap_feature_importance: pd.DataFrame | None
    support_score_distribution: pd.DataFrame
    feature_drift_report: pd.DataFrame
    grouped_features: pd.DataFrame
    grouped_contribs_df: pd.DataFrame
    unique_ids: pd.Series
    pred_probs: pd.Series
    pred_labels: pd.Series


def load_features_table(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    try:
        ft = dataio.read.read_features_table(file_path=path)
        logging.info("Loaded features table from %s", path)
        return ft
    except Exception as e:
        logging.warning("Features table missing/unreadable (%s). Continuing.", e)
        return None


def load_model_and_features(
    run_id: str,
) -> t.Tuple[h2o.model.model_base.ModelBase, t.List[str]]:
    model = h2o_utils.load_h2o_model(run_id)
    feat_names = modeling.h2o_ml.inference.get_h2o_used_features(model)
    if not feat_names:
        raise ValueError("Model reports zero used features.")
    return model, feat_names


def _split_modeling_df(
    df_all: pd.DataFrame, split_col: str | None
) -> t.Tuple[pd.DataFrame, pd.DataFrame]:
    if split_col:
        if split_col not in df_all.columns:
            raise ValueError(f"split_col='{split_col}' not in data.")
        df_train = df_all.loc[df_all[split_col].eq("train"), :].copy()
        df_test = df_all.loc[df_all[split_col].eq("test"), :].copy()
    else:
        logging.warning("No split_col configured; using all rows as both train/test.")
        df_train = df_all.copy()
        df_test = df_all.copy()
    if df_train.empty or df_test.empty:
        raise ValueError("Empty train/test split.")
    return df_train, df_test


def extract_and_split_training_data(
    experiment_id: str | None, split_col: str | None
) -> t.Tuple[pd.DataFrame, pd.DataFrame]:
    if not experiment_id:
        raise ValueError(
            "experiment_id is required to extract training data for background SHAP."
        )
    df_all = modeling.h2o_ml.evaluation.extract_training_data_from_model(experiment_id)
    return _split_modeling_df(df_all, split_col)


def sample_rows(df: pd.DataFrame, n: int, seed: int, where: str) -> pd.DataFrame:
    n = int(min(max(1, n), len(df)))
    if n == 0:
        raise ValueError(f"Cannot sample from empty dataframe at {where}")
    return df.sample(n=n, random_state=seed)


def imputer_for_run(run_id: str) -> modeling.h2o_ml.imputation.SklearnImputerWrapper:
    # on_new_missing="error" here is threshold-gated (see SklearnImputerWrapper
    # defaults): it only raises once multiple columns are simultaneously and
    # severely newly-missing vs. training, which is the systemic-bug signature
    # (e.g. a silent schema-alignment issue), not an isolated rare feature.
    return modeling.h2o_ml.imputation.SklearnImputerWrapper.load(
        run_id=run_id, on_new_missing="error"
    )


def calibrator_for_run(
    run_id: str,
) -> modeling.h2o_ml.calibration.SklearnCalibratorWrapper | None:
    return modeling.h2o_ml.calibration.SklearnCalibratorWrapper.load(run_id=run_id)


def align_features(
    df_imp: pd.DataFrame, model_feature_names: list[str], student_id_col: str
) -> t.Tuple[pd.DataFrame, pd.DataFrame]:
    missing = [c for c in model_feature_names if c not in df_imp.columns]
    if missing:
        raise ValueError(f"Imputed data missing model features: {missing}")
    if student_id_col not in df_imp.columns:
        raise ValueError(f"Missing student_id_col: {student_id_col}")
    return df_imp.loc[:, model_feature_names].copy(), df_imp[student_id_col].copy()


def predict_probs(
    features_df: pd.DataFrame,
    model: H2OEstimator,
    feature_names: list[str],
    pos_label: str,
    calibrator: t.Optional[modeling.h2o_ml.calibration.SklearnCalibratorWrapper] = None,
    classification_threshold: float = 0.5,
) -> t.Tuple[np.ndarray, np.ndarray]:
    labels, probs = modeling.h2o_ml.inference.predict_h2o(
        features=features_df,
        model=model,
        feature_names=feature_names,
        pos_label=pos_label,
        calibrator=calibrator,
        classification_threshold=classification_threshold,
    )
    return labels, probs


def compute_shap(
    model: H2OEstimator, features_df: pd.DataFrame, background_df: pd.DataFrame
) -> t.Tuple[pd.DataFrame, t.Optional[pd.DataFrame]]:
    return modeling.h2o_ml.inference.compute_h2o_shap_contributions(
        model=model, df=features_df, background_data=background_df
    )


def group_shap_and_features(
    contribs_df: pd.DataFrame, features_df: pd.DataFrame
) -> t.Tuple[pd.DataFrame, pd.DataFrame]:
    grouped_contribs_df = modeling.h2o_ml.inference.group_shap_values(contribs_df)
    grouped_features = modeling.h2o_ml.inference.group_feature_values(features_df)
    return grouped_contribs_df, grouped_features


def log_shap_plot(
    contribs_df: pd.DataFrame,
    features_df: pd.DataFrame,
    original_dtypes: t.Optional[dict[str, t.Any]],
    run_id: str,
) -> None:
    if mlflow.active_run():
        mlflow.end_run()
    try:
        with mlflow.start_run(run_id=run_id):
            modeling.h2o_ml.inference.plot_grouped_shap(
                contribs_df=contribs_df,
                features_df=features_df,
                original_dtypes=original_dtypes,
            )
    except Exception as e:
        logging.warning("Failed to log SHAP plot: %s", e)


def build_and_log_ranked_feature_table(
    *,
    grouped_features: pd.DataFrame,
    grouped_contribs_df: pd.DataFrame,
    features_table: pd.DataFrame | None,
    run_id: str,
    artifact_path: str = "selected_features",
    filename: str = "ranked_selected_features.csv",
    log_to_mlflow: bool = False,
    original_dtypes: t.Optional[dict[str, t.Any]] = None,
    schema_type: str | None = None,
) -> pd.DataFrame | None:
    """
    Builds the ranked SHAP feature-importance table.
    Logs a light version for the model card as a CSV artifact (only at training).
    Returns the DataFrame (or None if generation fails).
    """
    try:
        sfi = inference.generate_ranked_feature_table(
            features=grouped_features,
            shap_values=grouped_contribs_df.to_numpy(),
            features_table=features_table,
            metadata=True,
            original_dtypes=original_dtypes,
            schema_type=schema_type,
        )

        if sfi is None or sfi.empty:
            logging.warning("Ranked feature table is empty; skipping logging.")
            return sfi

        if log_to_mlflow:
            sfi_mc = sfi.drop(
                columns=["feature_name", "short_feature_desc", "long_feature_desc"]
            ).rename(
                columns={
                    "readable_feature_name": "Indicator Name",
                    "data_type": "Data Type",
                    "average_shap_magnitude": "Average SHAP Magnitude",
                }
            )
            if mlflow.active_run():
                mlflow.end_run()
            with mlflow.start_run(run_id=run_id):
                with tempfile.TemporaryDirectory() as td:
                    out_path = os.path.join(td, filename)
                    sfi_mc.to_csv(out_path, index=False)
                    mlflow.log_artifact(out_path, artifact_path=artifact_path)

        return sfi

    except Exception as e:
        logging.warning("Failed to build/log ranked feature table: %s", e)
        return None


# ---- main orchestration that both training & inference can call ----


def run_predictions(
    pred_cfg: PredConfig,
    pred_paths: PredPaths,
    *,
    run_type: RunType,
    df_inference: pd.DataFrame | None = None,
    df_modeling: pd.DataFrame | None = None,
    test_sample_cap: int = 200,
) -> PredOutputs:
    ft = load_features_table(pred_paths.features_table_path)
    model, model_feature_names = load_model_and_features(pred_cfg.model_run_id)
    imp = imputer_for_run(pred_cfg.model_run_id)
    cal = calibrator_for_run(pred_cfg.model_run_id)

    # ----- Build df_test (the rows to score) -----
    if run_type == RunType.TRAIN:
        # Prefer in-memory modeling data (pre-imputation) over the MLflow
        # full_dataset.parquet artifact, which is rebuilt via an H2O→pandas
        # roundtrip and can drop columns the imputer still requires.
        if df_modeling is not None:
            df_train, df_test_all = _split_modeling_df(df_modeling, pred_cfg.split_col)
        else:
            df_train, df_test_all = extract_and_split_training_data(
                pred_cfg.experiment_id, pred_cfg.split_col
            )
        df_test = sample_rows(
            df_test_all,
            min(test_sample_cap, len(df_test_all)),
            pred_cfg.random_state,
            "df_test(train)",
        )
    else:
        # PREDICT: inference input
        df_test = df_inference

        # get a training background unless caller provides one
        df_train, _ = extract_and_split_training_data(
            pred_cfg.experiment_id, pred_cfg.split_col
        )

    # ----- Impute & align for predictions -----
    df_test = _backfill_missing_program_one_hot_cols(df_test, imp.input_feature_names)
    df_test_imp = imp.transform(df_test)

    features_df, unique_ids = align_features(
        df_test_imp, model_feature_names, pred_cfg.student_id_col
    )

    df_train_imp = imp.transform(df_train)
    train_features = df_train_imp.loc[:, model_feature_names]
    feature_drift_report = drift_detection.log_numeric_ks_drift(
        train_features,
        features_df,
        context=f"numeric KS drift ({run_type.value})",
    )

    pred_labels, pred_probs = predict_probs(
        features_df,
        model,
        model_feature_names,
        str(pred_cfg.pos_label),
        calibrator=cal,
        classification_threshold=pred_cfg.classification_threshold,
    )

    # ----- Background for SHAP -----
    df_bd_raw = sample_rows(
        df_train,
        pred_cfg.background_data_sample,
        pred_cfg.random_state,
        "df_train(background)",
    )
    df_bd = imp.transform(df_bd_raw).loc[:, model_feature_names].copy()

    contribs_df = compute_shap(model, features_df, df_bd)
    grouped_contribs_df, grouped_features = group_shap_and_features(
        contribs_df, features_df
    )
    display_grouped_features = modeling.h2o_ml.inference.apply_missing_display_values(
        grouped_df=grouped_features,
        raw_df=df_test,
        feature_names=imp.input_feature_names or model_feature_names,
        missing_flags_df=features_df,
    )

    log_shap_plot(
        contribs_df,
        features_df,
        getattr(imp, "input_dtypes", None),
        pred_cfg.model_run_id,
    )

    # ----- Tables -----
    top_features_result = inference.select_top_features_for_display(
        features=display_grouped_features,
        unique_ids=unique_ids,
        predicted_probabilities=list(pred_probs),
        shap_values=grouped_contribs_df.to_numpy(),
        n_features=10,
        features_table=ft,
        schema_type=pred_cfg.schema_type,
    )

    sfi = build_and_log_ranked_feature_table(
        grouped_features=grouped_features,
        grouped_contribs_df=grouped_contribs_df,
        features_table=ft,
        run_id=pred_cfg.model_run_id,
        log_to_mlflow=(run_type == RunType.TRAIN),
        original_dtypes=getattr(imp, "input_dtypes", None),
        schema_type=pred_cfg.schema_type,
    )

    default_inference_params = {
        "num_top_features": 5,
        "min_prob_pos_label": 0.5,
    }
    ssd = inference.support_score_distribution_table(
        df_serving=grouped_features,
        unique_ids=unique_ids,
        pred_probs=pred_probs,
        shap_values=grouped_contribs_df,
        inference_params=(
            default_inference_params
            if pred_cfg.cfg_inference_params is None
            else pred_cfg.cfg_inference_params
        ),
        features_table=ft,
        schema_type=pred_cfg.schema_type,
    )

    return PredOutputs(
        top_features_result=top_features_result,
        shap_feature_importance=sfi,
        support_score_distribution=ssd,
        feature_drift_report=feature_drift_report,
        grouped_features=grouped_features,
        grouped_contribs_df=grouped_contribs_df,
        unique_ids=unique_ids,
        pred_probs=pred_probs,
        pred_labels=pred_labels,
    )
