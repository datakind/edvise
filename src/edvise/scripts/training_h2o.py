import typing as t
import logging
import argparse
import json
import pandas as pd
from dataclasses import dataclass
import mlflow
import os
import pathlib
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

from databricks.connect import DatabricksSession
from pyspark.sql import SparkSession
from mlflow.tracking import MlflowClient

from edvise import configs, modeling, dataio
from edvise.shared.schema_type import project_config_class
from edvise.modeling.h2o_ml import utils as h2o_utils
from edvise.reporting.model_card.base import ModelCard
from edvise.reporting.model_card.h2o_es import H2OESModelCard
from edvise.reporting.model_card.h2o_pdp import H2OPDPModelCard
from edvise.reporting.model_card.h2o_legacy import H2OLegacyModelCard

from edvise import utils as edvise_utils
from edvise.shared.logger import (
    resolve_run_path,
    local_fs_path,
    init_file_logging,
)
from edvise.shared.dashboard_metadata.pipeline_runs import (
    append_pipeline_run_event,
)
from edvise.shared.dashboard_metadata.pipeline_models import (
    upsert_pipeline_model,
)
from edvise.shared.validation import (
    require,
    require_attr,
    validate_tables_exist,
    ExpectedTable,
)


from edvise.modeling.inference import is_feature_defined_in_table
from edvise.scripts.predictions_h2o import (
    PredConfig,
    PredPaths,
    RunType,
    run_predictions,
)


@dataclass(frozen=True)
class SchemaSpec:
    schema_type: t.Literal["pdp", "edvise", "legacy"]
    cfg_schema: type[t.Any]
    model_card_cls: type["ModelCard[t.Any]"]
    features_table_path: str


def resolve_spec(args: argparse.Namespace) -> SchemaSpec:
    if args.schema_type == "pdp":
        return SchemaSpec(
            schema_type="pdp",
            cfg_schema=configs.pdp.PDPProjectConfig,
            model_card_cls=H2OPDPModelCard,
            features_table_path="shared/assets/features_table.toml",
        )

    if args.schema_type == "edvise":
        return SchemaSpec(
            schema_type="edvise",
            cfg_schema=configs.es.ESProjectConfig,
            model_card_cls=H2OESModelCard,
            features_table_path="shared/assets/features_table.toml",
        )

    if not args.features_table_path:
        raise ValueError("--features_table_path required when --schema_type=legacy")

    return SchemaSpec(
        schema_type="legacy",
        cfg_schema=configs.legacy.LegacyProjectConfig,
        model_card_cls=H2OLegacyModelCard,
        features_table_path=args.features_table_path,
    )


class TrainingParams(t.TypedDict, total=False):
    db_run_id: str
    institution_id: str
    student_id_col: str
    target_col: str
    split_col: t.Optional[str]
    pos_label: t.Optional[str | bool]
    calibrate_underpred: t.Optional[bool]
    primary_metric: str
    timeout_minutes: int
    exclude_cols: t.List[str]
    exclude_frameworks: t.Optional[t.List[str]]
    target_name: str
    checkpoint_name: str
    workspace_path: str
    seed: int
    classification_threshold: float
    classification_threshold_strategy: str


def _classification_threshold_from_run(
    run_id: str,
    *,
    fallback: float = 0.5,
    client: t.Optional[MlflowClient] = None,
) -> float:
    """Read the resolved classification_threshold logged on an MLflow run."""
    mlflow_client = client or MlflowClient()
    try:
        run = mlflow_client.get_run(run_id)
        if "classification_threshold" in run.data.params:
            return float(run.data.params["classification_threshold"])
    except Exception as exc:
        logging.warning(
            "Could not read classification_threshold from MLflow run %s: %s",
            run_id,
            exc,
        )
    return float(fallback)


class TrainingTask:
    """Performs feature selection and training the model for the pipeline."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.spec = resolve_spec(self.args)
        self.spark_session = self.get_spark_session()
        cfg_cls = project_config_class(getattr(args, "schema_type", "pdp"))
        self.cfg = dataio.read.read_config(
            self.args.config_file_path,
            schema=cfg_cls,
        )
        if self.spec.schema_type == "legacy":
            self.cfg = configs.legacy.apply_runtime_uc_catalog(
                t.cast(configs.legacy.LegacyProjectConfig, self.cfg),
                self.args.DB_workspace,
            )
        self.client = MlflowClient()
        h2o_utils.safe_h2o_init()
        os.environ["MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR"] = "false"

    def get_spark_session(self) -> SparkSession:
        """
        Attempts to create a Spark session.
        Returns:
            DatabricksSession | None: A Spark session if successful, None otherwise.
        """
        try:
            spark_session = DatabricksSession.builder.getOrCreate()
            logging.info("Spark session created successfully.")
            return spark_session
        except Exception:
            logging.error("Unable to create Spark session.")
            raise

    def write_delta(
        self,
        df: pd.DataFrame,
        table_name_suffix: str,
        label: t.Optional[str] = "Delta table",
    ) -> None:
        """Writes a DataFrame to a Delta Lake table in the institution's silver schema."""
        if df is None:
            msg = f"{label} is empty: cannot write inference summary tables."
            logging.error(msg)
            raise ValueError(msg)
        table_path = f"{self.args.DB_workspace}.{self.cfg.institution_id}_silver.{table_name_suffix}"
        dataio.write.to_delta_table(
            df=df, table_path=table_path, spark_session=self.spark_session
        )
        logging.info("%s data written to: %s", table_name_suffix, table_path)

    def _load_or_build_modeling_df(
        self,
        current_run_path: str,
    ) -> pd.DataFrame:
        """
        Returns the modeling dataset used for training.

        PDP:
          - prefer modeling.parquet if present
          - else read preprocessed.parquet -> feature selection -> write modeling.parquet

        Legacy:
          - read from cfg.datasets.silver.modeling (table_path or file_path)
          - do NOT run feature selection here
        """
        # Legacy: use config-specified path
        if self.spec.schema_type == "legacy":
            legacy_cfg = t.cast(configs.legacy.LegacyProjectConfig, self.cfg)
            modeling_dataset = legacy_cfg.datasets.silver.modeling
            if not modeling_dataset:
                raise ValueError(
                    "Legacy training requires cfg.datasets.silver.modeling to be configured"
                )

            # Try table paths first (Delta table), then file paths (parquet)
            # Support both new (train_*) and legacy (*) field names
            if modeling_dataset.table_path or modeling_dataset.train_table_path:
                table_path = (
                    modeling_dataset.train_table_path or modeling_dataset.table_path
                )
                if not table_path:
                    raise ValueError(
                        "Legacy training requires a non-empty table path in "
                        "cfg.datasets.silver.modeling"
                    )
                logging.info(
                    "Legacy: loading modeling dataset from Delta table: %s", table_path
                )
                df_modeling = dataio.read.from_delta_table(
                    table_path,
                    spark_session=self.spark_session,
                )
            elif modeling_dataset.file_path or modeling_dataset.train_file_path:
                file_path = (
                    modeling_dataset.train_file_path or modeling_dataset.file_path
                )
                if not file_path:
                    raise ValueError(
                        "Legacy training requires a non-empty file path in "
                        "cfg.datasets.silver.modeling"
                    )
                logging.info(
                    "Legacy: loading modeling dataset from file: %s", file_path
                )
                df_modeling = dataio.read.read_parquet(file_path)
            else:
                raise ValueError(
                    "Legacy training requires either table_path/train_table_path or "
                    "file_path/train_file_path in cfg.datasets.silver.modeling"
                )

            self._validate_modeling_contract(df_modeling)
            return df_modeling

        # PDP / Edvise: use run-specific path
        modeling_path = os.path.join(current_run_path, "modeling.parquet")
        modeling_path_local = local_fs_path(modeling_path)

        if os.path.exists(modeling_path_local):
            logging.info("Loading modeling.parquet: %s", modeling_path)
            df_modeling = pd.read_parquet(modeling_path_local)
            self._validate_modeling_contract(df_modeling)
            return df_modeling

        # PDP / Edvise fallback path
        preproc_path = os.path.join(current_run_path, "preprocessed.parquet")
        preproc_path_local = local_fs_path(preproc_path)
        if not os.path.exists(preproc_path_local):
            raise FileNotFoundError(
                f"Missing preprocessed.parquet at: {preproc_path} (local: {preproc_path_local})"
            )

        logging.info("PDP: loading preprocessed.parquet: %s", preproc_path)
        df_preprocessed = pd.read_parquet(preproc_path_local)

        logging.info("PDP: running feature selection")
        df_modeling = self.feature_selection(df_preprocessed)

        os.makedirs(local_fs_path(current_run_path), exist_ok=True)
        df_modeling.to_parquet(modeling_path_local, index=False)
        logging.info("Saved modeling.parquet: %s", modeling_path)

        self._validate_modeling_contract(df_modeling)
        return df_modeling

    def _validate_modeling_contract(self, df_modeling: pd.DataFrame) -> None:
        """
        Enforce the modeling dataset contract so training/inference/model cards stay consistent.
        """
        require(
            df_modeling is not None and not df_modeling.empty, "modeling df is empty"
        )
        require(df_modeling.columns.is_unique, "modeling df has duplicate columns")

        required_cols = [self.cfg.student_id_col, self.cfg.target_col]
        if self.cfg.split_col:
            required_cols.append(self.cfg.split_col)

        missing = [c for c in required_cols if c not in df_modeling.columns]
        require(not missing, f"modeling df missing required columns: {missing}")

        if self.cfg.split_col:
            allowed = {"train", "test", "validate"}
            bad = sorted(
                set(df_modeling[self.cfg.split_col].dropna().unique()) - allowed
            )
            require(
                not bad, f"Unexpected split values in '{self.cfg.split_col}': {bad}"
            )

        non_feature_cols = set(self.cfg.non_feature_cols)
        feature_cols = [c for c in df_modeling.columns if c not in non_feature_cols]
        require(
            len(feature_cols) > 0,
            "No feature columns found after excluding non_feature_cols",
        )

        meta_cols = {
            self.cfg.student_id_col,
            self.cfg.target_col,
            self.cfg.split_col,
            self.cfg.sample_weight_col,
        }
        forbidden = set(self.cfg.non_feature_cols) - meta_cols
        leak = sorted([c for c in feature_cols if c in forbidden])
        require(not leak, f"Student-group columns leaked into features: {leak}")

    def _validate_features_in_ft(self, df_modeling: pd.DataFrame) -> None:
        """
        Validate that:
        1. All features in modeling dataset match an exact or regex key in features_table
        2. All features have at least some non-null values
        """
        features_table_path = self.spec.features_table_path
        logging.info("Validating features from: %s", features_table_path)

        features_table = dataio.read.read_features_table(features_table_path)

        # Get feature columns from modeling dataset
        non_feature_cols = set(self.cfg.non_feature_cols)
        feature_cols = [c for c in df_modeling.columns if c not in non_feature_cols]

        # Check 1: All features exist in features_table (exact key or regex pattern)
        undefined_features = [
            f
            for f in feature_cols
            if not is_feature_defined_in_table(
                f, features_table, schema_type=self.spec.schema_type
            )
        ]
        if undefined_features:
            raise ValueError(
                f"Features in modeling dataset but not defined in features_table: {undefined_features}"
            )

        # Check 2: All features have non-null values
        null_features = []
        for feat in feature_cols:
            if df_modeling[feat].isna().all():
                null_features.append(feat)

        if null_features:
            raise ValueError(
                f"Features with all null values in modeling dataset: {null_features}"
            )

        logging.info(
            "Features validation passed: %d features validated (all defined in features_table with non-null values)",
            len(feature_cols),
        )

    def feature_selection(self, df_preprocessed: pd.DataFrame) -> pd.DataFrame:
        if self.cfg.modeling is None or self.cfg.modeling.feature_selection is None:
            raise ValueError(
                "FEATURE SELECTION SECTION OF MODELING DOES NOT EXIST IN THE CONFIG, PLEASE ADD"
            )
        if self.spec.schema_type == "legacy":
            raise RuntimeError(
                "feature_selection() should not run for legacy schools in this job. "
                "Legacy training must provide modeling.parquet."
            )
        modeling_cfg = self.cfg.modeling
        fs = modeling_cfg.feature_selection
        if (
            modeling_cfg.feature_selection is not None
            and modeling_cfg.feature_selection.force_include_cols is not None
        ):
            force_include_vars = modeling_cfg.feature_selection.force_include_cols
            # confirm each of the force_include_vars are in df_preprocessed columns
            for var in force_include_vars:
                if var not in df_preprocessed.columns:
                    raise ValueError(
                        f"FORCE INCLUDE VAR {var} NOT FOUND IN PREPROCESSED DATA COLUMNS"
                    )
        selection_params: t.Dict[str, t.Any] = fs.model_dump() if fs is not None else {}
        selection_params["non_feature_cols"] = self.cfg.non_feature_cols

        # NOTE: keeping autolog disabled feature selection onwards
        # otherwise, autolog will freak out during FS and
        # it will create a new run if we are calibrating our models
        # post h2o training
        mlflow.autolog(disable=True)

        df_selected = modeling.feature_selection.select_features(
            (
                df_preprocessed.loc[df_preprocessed[self.cfg.split_col].eq("train"), :]
                if self.cfg.split_col
                else df_preprocessed
            ),
            **selection_params,
        )
        df_modeling = df_preprocessed.loc[:, df_selected.columns]
        return df_modeling

    def train_model(self, df_modeling: pd.DataFrame) -> str:
        workspace_path = f"/Users/{self.args.ds_run_as}"

        if self.cfg.modeling is None or self.cfg.modeling.training is None:
            raise ValueError("Missing section of the config: modeling.training")
        if self.cfg.preprocessing is None:
            raise ValueError("Missing 'preprocessing' section in config.")
        if self.cfg.preprocessing.target is None:
            raise ValueError("Missing 'preprocessing.target' section in config.")
        if self.cfg.preprocessing.checkpoint is None:
            raise ValueError("Missing 'preprocessing.checkpoint' section in config.")
        if self.cfg.pos_label is None:
            raise ValueError("Missing 'pos_label' in config.")

        pos_label = self.cfg.pos_label

        modeling_cfg = self.cfg.modeling
        training_cfg = modeling_cfg.training
        preprocessing_cfg = self.cfg.preprocessing

        db_run_id = self.args.db_run_id or ""

        timeout_minutes = training_cfg.timeout_minutes or 10
        split_col = self.cfg.split_col or "split"

        exclude_cols = list(
            set((training_cfg.exclude_cols or []) + self.cfg.non_feature_cols)
            & set(df_modeling.columns)
        )

        calibrate_underpred = (
            self.cfg.model.calibrate_underpred
            if self.cfg.model and self.cfg.model.calibrate_underpred
            else False
        )

        classification_threshold = training_cfg.classification_threshold
        classification_threshold_strategy = (
            training_cfg.classification_threshold_strategy
        )

        training_params: TrainingParams = {
            "db_run_id": db_run_id,
            "institution_id": self.cfg.institution_id,
            "student_id_col": self.cfg.student_id_col,
            "target_col": self.cfg.target_col,
            "split_col": split_col,
            "pos_label": pos_label,
            "calibrate_underpred": calibrate_underpred,
            "primary_metric": training_cfg.primary_metric,
            "timeout_minutes": timeout_minutes,
            "exclude_cols": sorted(exclude_cols),
            "exclude_frameworks": training_cfg.exclude_frameworks,
            "target_name": preprocessing_cfg.target.name,
            "checkpoint_name": preprocessing_cfg.checkpoint.name,
            "workspace_path": workspace_path,
            "seed": self.cfg.random_state or 42,  # fallback to ensure it's an int
            "classification_threshold": classification_threshold,
            "classification_threshold_strategy": classification_threshold_strategy,
        }

        experiment_id, *_ = modeling.h2o_ml.training.run_h2o_automl_classification(
            df=df_modeling,
            **training_params,
            client=self.client,
        )

        return experiment_id

    def evaluate_models(self, df_modeling: pd.DataFrame, experiment_id: str) -> None:
        # Bias groups = configured student_group_cols present in the modeling
        # frame. Feature exclusion stays separate: non_feature_cols (ES unions
        # DEFAULT_ES_STUDENT_GROUP_COLS) so protected status fields never become
        # features even when omitted from student_group_cols. Missing configured
        # groups are skipped inside evaluate_bias.
        student_group_cols = list(self.cfg.student_group_cols or [])

        if self.cfg.split_col is not None:
            present_non_features = [
                c for c in self.cfg.non_feature_cols if c in df_modeling.columns
            ]
            df_features = df_modeling.drop(columns=present_non_features)
        else:
            raise ValueError("SPLIT COL DOES NOT EXIST IN THE CONFIG, PLEASE ADD")

        topn = 5
        if (mc := self.cfg.modeling) is not None and (ev := mc.evaluation) is not None:
            topn = ev.topn_runs_included

        top_runs = modeling.evaluation.get_top_runs(
            experiment_id,
            optimization_metrics=[
                "test_recall",
                "test_roc_auc",
                "test_log_loss",
                "test_f1",
                "overfit.score",
            ],
            topn_runs_included=topn,
        )
        logging.info("top run ids = %s", top_runs)

        for run_id in top_runs.values():
            with mlflow.start_run(run_id=run_id):
                logging.info(
                    "Run %s: Starting performance evaluation%s",
                    run_id,
                    " and bias assessment",
                )
                df_features_imp = (
                    modeling.h2o_ml.imputation.SklearnImputerWrapper.load_and_transform(
                        df=df_features,
                        run_id=run_id,
                    )
                )
                pos_label = (
                    self.cfg.pos_label if self.cfg.pos_label is not None else True
                )
                model = h2o_utils.load_h2o_model(run_id=run_id)
                calibrator = modeling.h2o_ml.calibration.SklearnCalibratorWrapper.load(
                    run_id=run_id
                )
                # Prefer each run's resolved threshold (logged during training)
                config_threshold = (
                    self.cfg.modeling.training.classification_threshold
                    if self.cfg.modeling and self.cfg.modeling.training
                    else 0.5
                )
                classification_threshold = _classification_threshold_from_run(
                    run_id,
                    fallback=config_threshold,
                    client=self.client,
                )
                labels, probs = modeling.h2o_ml.inference.predict_h2o(
                    features=df_features_imp,
                    model=model,
                    pos_label=pos_label,
                    calibrator=calibrator,
                    classification_threshold=classification_threshold,
                )
                df_pred = df_modeling.assign(
                    **{
                        self.cfg.pred_col: labels,
                        self.cfg.pred_prob_col: probs,
                    }
                )
                modeling.evaluation.evaluate_performance(
                    df_pred,
                    target_col=self.cfg.target_col,
                    pos_label=pos_label,
                )
                modeling.bias_detection.evaluate_bias(
                    df_pred,
                    student_group_cols=student_group_cols,
                    target_col=self.cfg.target_col,
                    pos_label=pos_label,
                    classification_threshold=classification_threshold,
                )
                logging.info("Run %s: Completed", run_id)

    def select_model(self, experiment_id: str, extra_save_paths: list[str]) -> None:
        topn = 5
        if (mc := self.cfg.modeling) is not None and (ev := mc.evaluation) is not None:
            topn = ev.topn_runs_included
        selected_runs = modeling.evaluation.get_top_runs(
            experiment_id,
            optimization_metrics=[
                "test_recall",
                "test_roc_auc",
                "test_log_loss",
                "test_bias_score_mean",
            ],
            topn_runs_included=topn,
        )
        logging.info("top run ids for model selection = %s", selected_runs)

        top_run_name, top_run_id = next(iter(selected_runs.items()))
        logging.info(f"Selected top run: {top_run_name} & {top_run_id}")

        config_threshold = (
            self.cfg.modeling.training.classification_threshold
            if self.cfg.modeling and self.cfg.modeling.training
            else 0.5
        )
        resolved_threshold = _classification_threshold_from_run(
            top_run_id,
            fallback=config_threshold,
            client=self.client,
        )
        edvise_utils.update_config.update_run_metadata(
            config_path=self.args.config_file_path,
            run_id=top_run_id,
            experiment_id=experiment_id,
            extra_save_paths=extra_save_paths,
        )
        # Persist the selected run's resolved cutoff so silver-volume config
        # consumers (inference fallback, API heatmap) match training/eval.
        edvise_utils.update_config.update_save_confirm_fields(
            config_path=self.args.config_file_path,
            updates={
                (
                    "modeling",
                    "training",
                    "classification_threshold",
                ): resolved_threshold,
            },
            extra_save_paths=extra_save_paths,
        )

        # create parameter for updated config post model-selection
        cfg_cls = project_config_class(getattr(self.args, "schema_type", "pdp"))
        self.cfg = dataio.read.read_config(
            self.args.config_file_path,
            schema=cfg_cls,
        )
        if self.spec.schema_type == "legacy":
            self.cfg = configs.legacy.apply_runtime_uc_catalog(
                t.cast(configs.legacy.LegacyProjectConfig, self.cfg),
                self.args.DB_workspace,
            )

    def _resolve_advisor_output_table_path(self) -> str:
        """
        Resolve the gold table path to write training advisor output to.

        Prefers an explicit ``datasets.gold.advisor_output.train_table_path`` from the
        project config (needed when multiple legacy models share one institution's gold
        schema, e.g. UNT freshmen vs. transfer, or JJC's per-checkpoint CUSP models —
        otherwise they'd all collide on the same hardcoded ``{gold_table_path}.advisor_output``
        table). Falls back to the legacy hardcoded path for schools that don't configure it.
        """
        if self.spec.schema_type == "legacy":
            legacy_cfg = t.cast(configs.legacy.LegacyProjectConfig, self.cfg)
            gold_datasets = legacy_cfg.datasets.gold or {}
            advisor_cfg = gold_datasets.get("advisor_output")
            configured_path: str | None = (
                advisor_cfg.train_table_path if advisor_cfg else None
            )
            if configured_path:
                return configured_path
        return f"{self.args.gold_table_path}.advisor_output"

    def make_predictions(self, df_modeling: pd.DataFrame) -> None:
        if self.cfg.model is None:
            raise ValueError("cfg.model is required for predictions")
        if self.cfg.inference is None:
            raise ValueError("cfg.inference is required for predictions")
        if self.cfg.pos_label is None:
            raise ValueError("cfg.pos_label is required for predictions")
        if self.cfg.random_state is None:
            raise ValueError("cfg.random_state is required for predictions")

        model_cfg = self.cfg.model
        inference_cfg = self.cfg.inference
        min_prob_pos_label = inference_cfg.min_prob_pos_label
        if min_prob_pos_label is None:
            min_prob_pos_label = 0.5
        background_data_sample = inference_cfg.background_data_sample
        if background_data_sample is None:
            background_data_sample = 500

        # Prefer selected run's resolved threshold; config is fallback / post-select copy
        config_threshold = (
            self.cfg.modeling.training.classification_threshold
            if self.cfg.modeling and self.cfg.modeling.training
            else 0.5
        )
        classification_threshold = _classification_threshold_from_run(
            model_cfg.run_id,
            fallback=config_threshold,
            client=self.client,
        )
        cfg = PredConfig(
            model_run_id=model_cfg.run_id,
            experiment_id=model_cfg.experiment_id,
            split_col=self.cfg.split_col,
            student_id_col=self.cfg.student_id_col,
            pos_label=self.cfg.pos_label,
            min_prob_pos_label=min_prob_pos_label,
            background_data_sample=background_data_sample,
            cfg_inference_params=inference_cfg.dict(),
            random_state=self.cfg.random_state,
            classification_threshold=classification_threshold,
            schema_type=self.spec.schema_type,
        )
        paths = PredPaths(features_table_path=self.spec.features_table_path)

        try:
            out = run_predictions(
                pred_cfg=cfg,
                pred_paths=paths,
                run_type=RunType.TRAIN,
                df_modeling=df_modeling,
            )

            # write gold artifacts
            advisor_output_table_path = self._resolve_advisor_output_table_path()
            dataio.write.to_delta_table(
                df=out.top_features_result,
                table_path=advisor_output_table_path,
                spark_session=self.spark_session,
            )

            # write to silver for FE tables
            self.write_delta(
                df=out.shap_feature_importance,
                table_name_suffix=f"training_{model_cfg.run_id}_shap_feature_importance",
                label="Training SHAP Feature Importance table",
            )

            self.write_delta(
                df=out.support_score_distribution,
                table_name_suffix=f"training_{model_cfg.run_id}_support_overview",
                label="Training Support Overview table",
            )

            # training-only logging
            if mlflow.active_run():
                mlflow.end_run()
            with mlflow.start_run(run_id=model_cfg.run_id):
                modeling.evaluation.log_confusion_matrix(
                    catalog=self.args.DB_workspace,
                    institution_id=self.cfg.institution_id,
                    automl_run_id=model_cfg.run_id,
                )
                modeling.h2o_ml.evaluation.log_roc_table(
                    catalog=self.args.DB_workspace,
                    institution_id=self.cfg.institution_id,
                    automl_run_id=model_cfg.run_id,
                    modeling_df=df_modeling,
                )

        finally:
            if mlflow.active_run():
                try:
                    mlflow.end_run()
                except Exception:
                    pass

    def list_all_mlflow_artifacts(
        self, client: MlflowClient, run_id: str, prefix: str = ""
    ) -> set[str]:
        out: set[str] = set()
        stack = [prefix]
        while stack:
            p = stack.pop()
            for a in client.list_artifacts(run_id, path=p):
                if getattr(a, "is_dir", False):
                    stack.append(a.path)
                else:
                    out.add(a.path)
        return out

    def validate_model_card_artifacts(
        self,
        *,
        card_cls: type["ModelCard[t.Any]"],
        mlflow_client: MlflowClient | None = None,
        validate_training_data_extract: bool = True,
    ) -> None:
        """
        Card-aware model-card prerequisite validation.

        Requires:
        - cfg.model.run_id + cfg.model.experiment_id exist
        - all required plot artifacts exist (card_cls.REQUIRED_PLOT_ARTIFACTS)
        - optionally: training data can be extracted (for card.extract_training_data)
        """
        cfg = self.cfg
        client = mlflow_client or self.client

        model_cfg: t.Any = require_attr(cfg, "model", "cfg.model must be set.")

        run_id: str = require_attr(model_cfg, "run_id", "cfg.model.run_id must be set.")
        experiment_id: str = require_attr(
            model_cfg, "experiment_id", "cfg.model.experiment_id must be set."
        )

        run_id = model_cfg.run_id
        experiment_id = model_cfg.experiment_id

        required_any = getattr(card_cls, "REQUIRED_PLOT_ARTIFACTS", None)

        require(
            isinstance(required_any, list)
            and len(required_any) > 0
            and all(isinstance(x, str) for x in required_any),
            f"{card_cls.__name__} must define REQUIRED_PLOT_ARTIFACTS as a non-empty list[str].",
        )
        available = self.list_all_mlflow_artifacts(client, run_id)
        required = t.cast(list[str], required_any)
        missing = [p for p in required if p not in available]
        require(
            not missing,
            f"{card_cls.__name__} prerequisites failed: MLflow run '{run_id}' missing required artifacts: {missing}",
        )

        if validate_training_data_extract:
            try:
                df = modeling.h2o_ml.evaluation.extract_training_data_from_model(
                    experiment_id
                )
                require(
                    df is not None and not df.empty,
                    f"Extracted training data is empty for experiment '{experiment_id}'.",
                )
                split_col = getattr(cfg, "split_col", None)
                if split_col:
                    require(
                        split_col in df.columns,
                        f"Configured split_col '{split_col}' missing from extracted training data.",
                    )
            except Exception as e:
                raise RuntimeError(
                    f"{card_cls.__name__} prerequisites failed: unable to extract training data for experiment '{experiment_id}': {e}"
                )

    def validate_train_tables(
        self,
        *,
        catalog: str,
        institution_id: str,
        run_id: str,
    ) -> None:
        silver_schema = f"{catalog}.{institution_id}_silver"
        train_tables = [
            ExpectedTable(
                f"{silver_schema}.training_{run_id}_shap_feature_importance",
                "training SHAP table (silver)",
            ),
            ExpectedTable(
                f"{silver_schema}.training_{run_id}_support_overview",
                "training support overview (silver)",
            ),
        ]

        validate_tables_exist(self.spark_session, train_tables)

    def register_model(self) -> str:
        assert self.cfg.preprocessing is not None, "preprocessing config is required"
        assert self.cfg.model is not None, "model config is required"
        model_name = modeling.registration.get_model_name_from_config(
            preprocessing=self.cfg.preprocessing,
            institution_id=self.cfg.institution_id,
        )
        try:
            modeling.registration.register_mlflow_model(
                model_name,
                self.cfg.institution_id,
                run_id=self.cfg.model.run_id,
                catalog=self.args.DB_workspace,
                registry_uri="databricks-uc",
                mlflow_client=self.client,
            )
        except Exception as e:
            logging.warning("Failed to register model: %s", e)

        return model_name

    def _defer_model_card_to_postprocessing(self) -> bool:
        """Legacy bias-mitigation cards are written after school postprocessing."""
        from edvise.configs.legacy import bias_mitigation_is_configured
        from edvise.scripts.legacy_postprocessing import (
            legacy_postprocess_script_exists,
            should_defer_model_card_to_postprocessing,
        )

        post = getattr(self.cfg, "postprocessing", None)
        enabled = bool(post is not None and getattr(post, "enabled", False))
        script_exists = False
        if (
            self.spec.schema_type == "legacy"
            and enabled
            and bias_mitigation_is_configured(self.cfg)
        ):
            script_exists = legacy_postprocess_script_exists(self.args)
        return should_defer_model_card_to_postprocessing(
            schema_type=self.spec.schema_type,
            cfg=self.cfg,
            postprocessing_enabled=enabled,
            postprocess_script_exists=script_exists,
        )

    def create_model_card(self, model_name):
        # Initialize card
        card = self.spec.model_card_cls(
            config=self.cfg,
            catalog=self.args.DB_workspace,
            model_name=model_name,
            mlflow_client=self.client,
        )
        # Build context and download artifacts
        card.build()

        # Reload & publish
        card.reload_card()
        card.export_to_pdf()

    def run(self):
        """Executes the training pipeline and saves result (training only)."""
        # This task is for training runs only; enforce it explicitly.
        if getattr(self.args, "job_type", "training") != "training":
            raise ValueError("TrainingTask must be run with --job_type training.")

        # Ensure correct folder: training or inference
        current_run_path = resolve_run_path(
            self.args, self.cfg, self.args.silver_volume_path
        )
        current_run_path_local = local_fs_path(current_run_path)
        os.makedirs(current_run_path_local, exist_ok=True)

        # Copy features_table file to run folder for legacy schools
        if self.spec.schema_type == "legacy":
            import shutil

            features_table_src = local_fs_path(self.spec.features_table_path)
            features_table_name = os.path.basename(self.spec.features_table_path)
            features_table_dest = os.path.join(
                current_run_path_local, features_table_name
            )
            logging.info(
                "Copying features table from %s to %s",
                features_table_src,
                features_table_dest,
            )
            shutil.copy2(features_table_src, features_table_dest)

        df_modeling = self._load_or_build_modeling_df(
            current_run_path=current_run_path,
        )

        logging.info("Validating all selected features exist in features_table")
        self._validate_features_in_ft(df_modeling)

        logging.info("Training model")
        # Convert to pandas nullable dtypes right before training to preserve nullable dtypes prior to sklearn imputation
        df_modeling = df_modeling.convert_dtypes()
        experiment_id = self.train_model(df_modeling)

        logging.info("Evaluating models")
        self.evaluate_models(df_modeling, experiment_id)

        logging.info("Selecting best model")
        self.select_model(
            experiment_id, [os.path.join(current_run_path, self.args.config_file_name)]
        )

        logging.info("Generating training predictions & SHAP values")
        self.make_predictions(df_modeling=df_modeling)

        logging.info("Validate training tables were created for FE")
        self.validate_train_tables(
            catalog=self.args.DB_workspace,
            institution_id=self.cfg.institution_id,
            run_id=self.cfg.model.run_id,  # NOTE: using model run ID here as the "run id"
        )

        logging.info("Validate that model artifacts needed for model card exist")
        self.validate_model_card_artifacts(card_cls=self.spec.model_card_cls)

        logging.info("Registering model in UC gold volume")
        model_name = self.register_model()

        if self._defer_model_card_to_postprocessing():
            logging.info(
                "Deferring the model card until after legacy postprocessing "
                "because [modeling.bias_mitigation] is set."
            )
        else:
            logging.info("Generating model card")
            self.create_model_card(model_name)

        logging.info("Updating pipeline version in config")
        # Persist the runtime pipeline version (git tag / commit used by the job)
        if getattr(self.args, "pipeline_version", None):
            edvise_utils.update_config.update_pipeline_version(
                config_path=self.args.config_file_path,
                pipeline_version=self.args.pipeline_version,
                extra_save_paths=[
                    os.path.join(current_run_path, self.args.config_file_name)
                ],
            )
        else:
            logging.info("No pipeline_version provided; skipping config update.")

        logging.info("Updating folder name to model id")
        # Rename the RUN ROOT folder (one level up from the 'training' subdir) to model.run_id
        run_root = os.path.dirname(current_run_path)
        dest_root = os.path.join(self.args.silver_volume_path, self.cfg.model.run_id)
        logging.info("Renaming run root:\n  from: %s\n    to: %s", run_root, dest_root)
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:
                pass
        logging.shutdown()
        os.replace(local_fs_path(run_root), local_fs_path(dest_root))


def parse_arguments() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="H2o training for pipeline.")
    parser.add_argument("--pipeline_version", type=str, required=False)
    parser.add_argument("--DB_workspace", type=str, required=True)
    parser.add_argument("--silver_volume_path", type=str, required=True)
    parser.add_argument(
        "--config_file_path",
        type=str,
        default="",
        help="PDP: path to config TOML (typically bronze). Legacy: leave empty; resolved from UC training_inputs.",
    )
    parser.add_argument("--db_run_id", type=str, required=False)
    parser.add_argument("--ds_run_as", type=str, required=False)
    parser.add_argument("--gold_table_path", type=str, required=True)
    parser.add_argument(
        "--config_file_name",
        type=str,
        default="",
        help=(
            "Config TOML basename: PDP silver run folder; legacy UC training_inputs "
            "(default config.toml)."
        ),
    )
    parser.add_argument(
        "--schema_type",
        type=str,
        default="pdp",
        choices=["pdp", "edvise", "legacy"],
        help="pdp | edvise | legacy — selects project config schema.",
    )
    parser.add_argument("--job_type", type=str, choices=["training"], required=False)
    parser.add_argument(
        "--features_table_path",
        type=str,
        default="",
        help="Legacy: leave empty; resolved from UC bronze training_inputs volume.",
    )
    parser.add_argument(
        "--features_table_name",
        type=str,
        default="",
        help="Legacy only: features TOML basename under bronze training_inputs (default features_table.toml).",
    )
    parser.add_argument(
        "--databricks_institution_name",
        type=str,
        default="",
        help="Legacy only: institution folder under SSI pipelines/ for workspace TOML resolution.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="",
        help=(
            "Legacy only: SSI folder under pipelines/<inst>/ with preprocessing.py, or full UC "
            "name catalog.inst_gold.<folder>; the short segment is used."
        ),
    )
    parser.add_argument(
        "--ssi_pipelines_workspace_root",
        type=str,
        default="",
        help="Legacy only: optional override for .../student-success-intervention/pipelines path.",
    )
    return parser.parse_args()


def _apply_legacy_training_uc_toml_paths(args: argparse.Namespace) -> None:
    """For schema_type=legacy, load config and features TOMLs from UC training_inputs."""
    if args.schema_type != "legacy":
        return
    from edvise.scripts.legacy_preprocessing import (
        DEFAULT_FEATURES_TABLE_NAME,
        DEFAULT_LEGACY_CONFIG_BASENAME,
        copy_legacy_uc_config_for_training,
        resolve_legacy_training_toml_paths,
    )

    inst = (args.databricks_institution_name or "").strip()
    if not inst:
        raise SystemExit(
            "--databricks_institution_name is required when --schema_type=legacy"
        )
    cfg_name = (getattr(args, "config_file_name", None) or "").strip()
    if not cfg_name:
        cfg_name = DEFAULT_LEGACY_CONFIG_BASENAME
    feat_name = (getattr(args, "features_table_name", None) or "").strip()
    if not feat_name:
        feat_name = DEFAULT_FEATURES_TABLE_NAME
    try:
        cfg_path, feat_path = resolve_legacy_training_toml_paths(
            args.DB_workspace,
            inst,
            config_file_name=cfg_name,
            features_table_name=feat_name,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    cfg_path = copy_legacy_uc_config_for_training(cfg_path)

    args.config_file_path = cfg_path
    args.features_table_path = feat_path
    args.config_file_name = cfg_name
    logging.info(
        "Legacy training: UC config %s (writable copy), features %s",
        cfg_path,
        feat_path,
    )


def _try_set_training_postprocess_task_values(
    *,
    silver_volume_path: str,
    config_file_name: str,
    model_run_id: str,
) -> None:
    """Expose updated training config path for downstream legacy_postprocessing."""
    from edvise.utils.databricks import get_dbutils_or_none

    if not model_run_id:
        return
    config_path = os.path.join(
        silver_volume_path.rstrip("/"),
        model_run_id,
        "training",
        config_file_name,
    )
    dbutils = get_dbutils_or_none()
    if dbutils is None:
        logging.warning(
            "dbutils not available; training postprocess task values not set."
        )
        return
    dbutils.jobs.taskValues.set(key="training_config_path", value=config_path)
    dbutils.jobs.taskValues.set(key="model_run_id", value=model_run_id)
    logging.info(
        "Task values set for training postprocessing: training_config_path=%s",
        config_path,
    )


if __name__ == "__main__":
    args = parse_arguments()
    if not getattr(args, "job_type", None):
        args.job_type = "training"
        logging.info("No --job_type passed; defaulting to job_type='training'.")
    if args.schema_type == "legacy":
        _apply_legacy_training_uc_toml_paths(args)
    else:
        if not (args.config_file_path or "").strip():
            raise SystemExit(
                "--config_file_path is required when --schema_type is pdp or edvise"
            )
        if not (args.config_file_name or "").strip():
            raise SystemExit(
                "--config_file_name is required when --schema_type is pdp or edvise"
            )
    # try:
    #     if args.legacy_schemas_path:
    #         sys.path.append(args.legacy_schemas_path)
    #         schemas = importlib.import_module("schemas")
    #         logging.info("Using legacy schemas")
    # except Exception:
    #     logging.info("Using default schemas")

    task = TrainingTask(args)
    # Attach per-run file logging under the resolved run folder
    log_path = init_file_logging(
        args,
        task.cfg,
        logger_name=__name__,
        log_file_name=f"{args.schema_type}_training.log",
    )
    # Best-effort: infer databricks_institution_name from volume path like:
    # /Volumes/<catalog>/<inst>_silver/silver_volume
    databricks_institution_name = None
    try:
        for seg in pathlib.PurePosixPath(getattr(args, "silver_volume_path", "")).parts:
            if seg.endswith("_silver"):
                databricks_institution_name = seg[: -len("_silver")]
                break
    except Exception:
        databricks_institution_name = None
    # Best-effort: log which training cohort(s) are configured/used.
    cohort = None
    try:
        modeling_cfg = getattr(task.cfg, "modeling", None)
        training_cfg = (
            getattr(modeling_cfg, "training", None)
            if modeling_cfg is not None
            else None
        )
        cohorts = (
            getattr(training_cfg, "cohort", None) if training_cfg is not None else None
        )
        if cohorts:
            cohort = json.dumps(cohorts, default=str)
    except Exception:
        cohort = None
    append_pipeline_run_event(
        catalog=args.DB_workspace,
        run_id=getattr(args, "db_run_id", None),
        run_type="training",
        event="started",
        institution_id=getattr(task.cfg, "institution_id", None),
        databricks_institution_name=databricks_institution_name,
        cohort=cohort,
        model_run_id=getattr(getattr(task.cfg, "model", None), "run_id", None),
        experiment_id=getattr(getattr(task.cfg, "model", None), "experiment_id", None),
        pipeline_version=getattr(args, "pipeline_version", None),
        payload={"config_file_path": getattr(args, "config_file_path", None)},
    )
    try:
        task.run()

        model_name = None
        try:
            if task.cfg.preprocessing is not None:
                model_name = modeling.registration.get_model_name_from_config(
                    preprocessing=task.cfg.preprocessing,
                    institution_id=task.cfg.institution_id,
                )
        except Exception:
            model_name = None

        model_card_path = None
        if model_name:
            model_card_path = (
                f"/Volumes/{args.DB_workspace}/"
                f"{task.cfg.institution_id}_gold/gold_volume/model_cards/"
                f"{getattr(getattr(task.cfg, 'model', None), 'run_id', '')}/"
                f"model-card-{model_name}.pdf"
            )

        # Model registry table (one row per model run id / UC version)
        try:
            upsert_pipeline_model(
                catalog=args.DB_workspace,
                institution_id=databricks_institution_name
                or getattr(task.cfg, "institution_id", None),
                model_name=model_name,
                model_run_id=getattr(getattr(task.cfg, "model", None), "run_id", None),
                training_run_id=getattr(args, "db_run_id", None),
                training_cohort_dataset_name=getattr(
                    getattr(task.cfg, "datasets", None), "raw_cohort", None
                ),
                training_course_dataset_name=getattr(
                    getattr(task.cfg, "datasets", None), "raw_course", None
                ),
                model_card_path=model_card_path,
                payload={
                    "experiment_id": getattr(
                        getattr(task.cfg, "model", None), "experiment_id", None
                    ),
                    "pipeline_version": getattr(args, "pipeline_version", None),
                    "config_file_path": getattr(args, "config_file_path", None),
                },
            )
        except Exception:
            # Best-effort only; never fail training for dashboard metadata.
            pass

        append_pipeline_run_event(
            catalog=args.DB_workspace,
            run_id=getattr(args, "db_run_id", None),
            run_type="training",
            event="completed",
            institution_id=getattr(task.cfg, "institution_id", None),
            databricks_institution_name=databricks_institution_name,
            cohort=cohort,
            model_run_id=getattr(getattr(task.cfg, "model", None), "run_id", None),
            experiment_id=getattr(
                getattr(task.cfg, "model", None), "experiment_id", None
            ),
            pipeline_version=getattr(args, "pipeline_version", None),
        )
        _try_set_training_postprocess_task_values(
            silver_volume_path=args.silver_volume_path,
            config_file_name=args.config_file_name,
            model_run_id=getattr(getattr(task.cfg, "model", None), "run_id", "") or "",
        )
    except Exception as e:
        append_pipeline_run_event(
            catalog=args.DB_workspace,
            run_id=getattr(args, "db_run_id", None),
            run_type="training",
            event="failed",
            institution_id=getattr(task.cfg, "institution_id", None),
            databricks_institution_name=databricks_institution_name,
            cohort=cohort,
            model_run_id=getattr(getattr(task.cfg, "model", None), "run_id", None),
            experiment_id=getattr(
                getattr(task.cfg, "model", None), "experiment_id", None
            ),
            pipeline_version=getattr(args, "pipeline_version", None),
            error_message=str(e),
        )
        raise
    # --- Final flush & shutdown ---
    root_logger = logging.getLogger()
    for h in root_logger.handlers:
        try:
            h.flush()
        except Exception:
            pass
    logging.shutdown()
