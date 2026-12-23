"""
Databricks job: Model inference for Edvise

Refactored to use the shared predictions pipeline (run_predictions) for:
- loading model + imputer
- aligning features
- scoring
- SHAP computation + grouping
- building output tables

Writes results to Unity Catalog Delta tables and exports CSV.
"""

from __future__ import annotations
import argparse
import csv
import json
import logging
import os
import shutil
import sys
import typing as t
from email.headerregistry import Address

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

import mlflow
import pandas as pd

from databricks.sdk import WorkspaceClient
from mlflow.tracking import MlflowClient

# Project modules
import edvise.dataio as dataio
import edvise.modeling as modeling
from edvise.configs.legacy import LegacyProjectConfig, apply_runtime_uc_catalog
from edvise.configs.pdp import PDPProjectConfig
from edvise.configs.es import ESProjectConfig
from edvise.shared.schema_type import (
    is_legacy_schema,
    project_config_class,
    resolve_features_table_path,
)
from edvise.utils import emails
from edvise.utils.databricks import get_spark_session
from edvise.feature_generation.assemble_student_terms import (
    course_level_labels_for_run,
)
from edvise.feature_generation.course import course_level_pattern_for_config
from edvise.modeling.inference import (
    features_box_whiskers_table,
    sample_features_with_most_impact_students,
    top_n_features,
)
from edvise.shared.logger import resolve_run_path, local_fs_path
from edvise.shared.dashboard_metadata.pipeline_runs import append_pipeline_run_event
from edvise.shared.validation import (
    validate_tables_exist,
    ExpectedTable,
)

# Shared predictions pipeline (your extracted module)
from edvise.scripts.predictions_h2o import (
    PredConfig,
    PredPaths,
    RunType,
    run_predictions,
)

# Disable mlflow autologging (prevents conflicts in Databricks)
mlflow.autolog(disable=True)

# Logging
logging.basicConfig(level=logging.INFO)
logging.getLogger("py4j").setLevel(logging.WARNING)


class ModelInferenceTask:
    """Encapsulates the model inference logic for the SST pipeline."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.spark_session = get_spark_session()
        cfg_cls = project_config_class(args.schema_type)
        self.cfg = dataio.read.read_config(self.args.config_file_path, schema=cfg_cls)
        if is_legacy_schema(args.schema_type):
            self.cfg = apply_runtime_uc_catalog(
                t.cast(LegacyProjectConfig, self.cfg), self.args.DB_workspace
            )
        self.features_table_path = resolve_features_table_path(
            args.schema_type, args.features_table_path
        )
        # Populated by load_mlflow_model()
        self.model_run_id: str | None = None
        self.model_experiment_id: str | None = None

    def read_config(
        self, config_file_path: str
    ) -> PDPProjectConfig | ESProjectConfig | LegacyProjectConfig:
        cfg_cls = project_config_class(self.args.schema_type)
        try:
            return dataio.read.read_config(config_file_path, schema=cfg_cls)
        except FileNotFoundError:
            logging.error("Configuration file not found at %s", config_file_path)
            raise
        except Exception as e:
            logging.error("Error reading configuration file: %s", e)
            raise

    def load_mlflow_model_metadata(self) -> None:
        """Discover UC model latest version -> run_id + experiment_id (no model object needed here)."""
        client = MlflowClient(registry_uri="databricks-uc")

        # Assert preprocessing is not None (should be validated by config loading)
        assert self.cfg.preprocessing is not None, "preprocessing config is required"

        self.model_name = modeling.registration.get_model_name_from_config(
            preprocessing=self.cfg.preprocessing,
            institution_id=self.cfg.institution_id,
        )
        full_model_name = (
            f"{self.args.DB_workspace}."
            f"{self.args.databricks_institution_name}_gold."
            f"{self.model_name}"
        )

        mv = max(
            client.search_model_versions(f"name='{full_model_name}'"),
            key=lambda v: int(v.version),
        )
        self.model_run_id = mv.run_id
        run = client.get_run(self.model_run_id)
        self.model_experiment_id = run.info.experiment_id

        logging.info(
            "Using UC model %s (version=%s) with run_id=%s, experiment_id=%s",
            full_model_name,
            mv.version,
            self.model_run_id,
            self.model_experiment_id,
        )

    def validate_inference_tables(
        self,
        *,
        catalog: str,
        institution_id: str,
        run_id: str,
    ) -> None:
        silver_schema = f"{catalog}.{institution_id}_silver"
        inference_tables = [
            ExpectedTable(
                f"{silver_schema}.inference_{run_id}_features_with_most_impact",
                "inference features with most impact (silver)",
            ),
            ExpectedTable(
                f"{silver_schema}.inference_{run_id}_shap_feature_importance",
                "inference shap table (silver)",
            ),
            ExpectedTable(
                f"{silver_schema}.inference_{run_id}_support_overview",
                "inference support overview table (silver)",
            ),
            ExpectedTable(
                f"{silver_schema}.inference_{run_id}_box_plot_table",
                "inference box plot table (silver)",
            ),
            ExpectedTable(
                f"{silver_schema}.inference_{run_id}_feature_drift",
                "inference numeric feature drift report (silver)",
            ),
        ]

        validate_tables_exist(self.spark_session, inference_tables)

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

    def get_sst_api_key(
        self,
        scope: str = "sst",
        key: str = "SST_API_KEY",
    ) -> str:
        """
        Retrieve SST API key from Databricks Secrets.

        This is required for legacy-school inference runs that interact with FE APIs.
        """
        w = WorkspaceClient()
        api_key = w.dbutils.secrets.get(scope=scope, key=key).strip()
        logging.info(
            "Loaded SST API key (masked): len=%d prefix=%s suffix=%s",
            len(api_key),
            api_key[:4],
            api_key[-4:],
        )
        if not api_key:
            raise RuntimeError(
                f"Missing SST API key in Databricks secrets "
                f"(scope='{scope}', key='{key}')"
            )
        return api_key

    def run(self) -> None:
        # Enforce inference mode
        if getattr(self.args, "job_type", "inference") != "inference":
            raise ValueError(
                "ModelInferenceTask must be run with --job_type inference."
            )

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

        if self.cfg.model is None or self.cfg.model.run_id is None:
            raise ValueError("cfg.model.run_id must be set for inference runs.")
        # Use canonical per-run folder: <silver>/<run_id>/inference/
        current_run_path = resolve_run_path(
            self.args, self.cfg, self.args.silver_volume_path
        )
        current_run_path_local = local_fs_path(current_run_path)

        logging.info(
            "Loading UC model metadata (run_id + experiment_id) from: %s",
            current_run_path_local,
        )
        self.load_mlflow_model_metadata()
        assert self.model_run_id and self.model_experiment_id

        logging.info("Reading the processed dataset")

        # Legacy: read from config-specified path
        if is_legacy_schema(self.args.schema_type):
            legacy_cfg = t.cast(LegacyProjectConfig, self.cfg)
            model_features_dataset = legacy_cfg.datasets.silver.model_features
            if not model_features_dataset:
                raise ValueError(
                    "Legacy inference requires cfg.datasets.silver.model_features to be configured"
                )

            # Try table paths first (Delta table), then file paths (parquet)
            # Support both new (predict_*) and legacy (*) field names for inference
            if (
                model_features_dataset.table_path
                or model_features_dataset.predict_table_path
            ):
                table_path = (
                    model_features_dataset.predict_table_path
                    or model_features_dataset.table_path
                )
                if not table_path:
                    raise ValueError(
                        "Legacy inference requires a non-empty table path in "
                        "cfg.datasets.silver.model_features"
                    )
                logging.info(
                    "Legacy: loading model_features dataset from Delta table: %s",
                    table_path,
                )
                df_processed = dataio.read.from_delta_table(
                    table_path,
                    spark_session=self.spark_session,
                )
            elif (
                model_features_dataset.file_path
                or model_features_dataset.predict_file_path
            ):
                file_path = (
                    model_features_dataset.predict_file_path
                    or model_features_dataset.file_path
                )
                if not file_path:
                    raise ValueError(
                        "Legacy inference requires a non-empty file path in "
                        "cfg.datasets.silver.model_features"
                    )
                logging.info(
                    "Legacy: loading model_features dataset from file: %s", file_path
                )
                df_processed = dataio.read.read_parquet(file_path)
            else:
                raise ValueError(
                    "Legacy inference requires either table_path or predict_table_path / "
                    "file_path or predict_file_path in cfg.datasets.silver.model_features"
                )

            logging.info(
                "Legacy: using model_features as written by preprocessing "
                "(apply term/cohort filtering in predict-time preprocessing; "
                "see legacy_preprocessing --term_filter)."
            )
        else:
            # PDP: use run-specific path
            preproc_path = os.path.join(current_run_path, "preprocessed.parquet")
            preproc_path_local = local_fs_path(preproc_path)
            if not os.path.exists(preproc_path_local):
                raise FileNotFoundError(
                    f"Missing preprocessed.parquet at: {preproc_path} (local: {preproc_path_local})"
                )
            df_processed = dataio.read.read_parquet(preproc_path_local)

        logging.info("Sending kickoff email")
        self._send_kickoff_email()

        logging.info("Configuring + calling the shared predictions pipeline")
        inf = self.cfg.inference
        min_prob_pos_label = (
            0.5
            if inf is None or inf.min_prob_pos_label is None
            else inf.min_prob_pos_label
        )

        background_data_sample = (
            500
            if inf is None or inf.background_data_sample is None
            else inf.background_data_sample
        )
        inference_params = (
            {"num_top_features": 5, "min_prob_pos_label": 0.5}
            if inf is None or inf.dict() is None
            else inf.dict()
        )

        # Prefer MLflow-resolved threshold from training; then config; then 0.5
        config_threshold = (
            self.cfg.modeling.training.classification_threshold
            if self.cfg.modeling and self.cfg.modeling.training
            else modeling.h2o_ml.utils.DEFAULT_CLASSIFICATION_THRESHOLD
        )
        classification_threshold = (
            modeling.h2o_ml.utils.get_classification_threshold_from_run(
                self.model_run_id,
                fallback=config_threshold,
            )
        )
        logging.info("Using classification threshold: %s", classification_threshold)
        course_level_labels = course_level_labels_for_run(
            current_run_path,
            pattern=course_level_pattern_for_config(self.cfg),
        )

        pred_cfg = PredConfig(
            model_run_id=self.model_run_id,
            experiment_id=self.model_experiment_id,
            split_col=self.cfg.split_col,
            student_id_col=self.cfg.student_id_col,
            pos_label=("true" if self.cfg.pos_label is None else self.cfg.pos_label),
            min_prob_pos_label=min_prob_pos_label,
            background_data_sample=background_data_sample,
            random_state=(
                12345 if self.cfg.random_state is None else self.cfg.random_state
            ),
            cfg_inference_params=inference_params,
            classification_threshold=classification_threshold,
            schema_type=self.args.schema_type,
            course_level_labels=course_level_labels,
        )
        # Choose the correct features table path your project uses
        features_table_path = self.features_table_path

        pred_paths = PredPaths(
            features_table_path=features_table_path,
        )

        out = run_predictions(
            pred_cfg=pred_cfg,
            pred_paths=pred_paths,
            run_type=RunType.PREDICT,
            df_inference=df_processed,
        )

        logging.info("Building & writing the 'predicted_dataset' table")
        predicted_df = pd.DataFrame(
            {
                self.cfg.student_id_col: out.unique_ids.values,
                "predicted_prob": out.pred_probs,
                "predicted_label": out.pred_labels,
            }
        )
        self.write_delta(
            df=predicted_df,
            table_name_suffix=f"predicted_dataset_{self.args.db_run_id}",
            label="Prediction dataset",
        )
        support_scores = pd.DataFrame(
            {
                "student_id": out.unique_ids.values,
                "support_score": out.pred_probs,
            }
        )

        logging.info("Creating FE tables")
        inference_features_with_most_impact = top_n_features(
            grouped_features=out.grouped_features,
            unique_ids=out.unique_ids,
            grouped_shap_values=out.grouped_contribs_df,
            features_table_path=features_table_path,
            schema_type=self.args.schema_type,
            course_level_labels=course_level_labels,
            features_table=out.features_table,
        ).merge(support_scores, on="student_id", how="left")
        inference_features_with_most_impact = sample_features_with_most_impact_students(
            inference_features_with_most_impact
        )

        box_whiskers_table = features_box_whiskers_table(
            features=out.grouped_features,
            shap_values=out.grouped_contribs_df.values,
            features_table_path=features_table_path,
            schema_type=self.args.schema_type,
            course_level_labels=course_level_labels,
            features_table=out.features_table,
        )

        logging.info("Writing FE tables")
        tables = {
            f"inference_{self.args.db_run_id}_features_with_most_impact": (
                inference_features_with_most_impact,
                "Inference features with most impact",
            ),
            f"inference_{self.args.db_run_id}_shap_feature_importance": (
                out.shap_feature_importance,
                "Shap Feature Importance",
            ),
            f"inference_{self.args.db_run_id}_support_overview": (
                out.support_score_distribution,
                "Support overview table",
            ),
            f"inference_{self.args.db_run_id}_box_plot_table": (
                box_whiskers_table,
                "Box plot table",
            ),
            f"inference_{self.args.db_run_id}_feature_drift": (
                out.feature_drift_report,
                "Feature drift report",
            ),
        }

        for suffix, (df, label) in tables.items():
            self.write_delta(df, suffix, label)

        logging.info("Validating inference tables were created for FE")
        self.validate_inference_tables(
            catalog=self.args.DB_workspace,
            institution_id=self.cfg.institution_id,
            run_id=self.args.db_run_id,  # NOTE: using inference job ID here as the "run id"
        )

        # 8) Export a CSV of the main “inference_output” (use top_features_result here)
        self._export_csv_with_spark(
            df=out.top_features_result,
            dest_dir=f"{self.args.job_root_dir}/ext/",
            basename="inference_output",
        )

        logging.info("Inference task completed successfully.")

    def _send_kickoff_email(self) -> None:
        w = WorkspaceClient()
        MANDRILL_USERNAME = w.dbutils.secrets.get(scope="sst", key="MANDRILL_USERNAME")
        MANDRILL_PASSWORD = w.dbutils.secrets.get(scope="sst", key="MANDRILL_PASSWORD")
        SENDER_EMAIL = Address("Datakind Info", "help", "datakind.org")

        cc_email_list = [self.args.DK_CC_EMAIL] if self.args.DK_CC_EMAIL else []
        emails.send_inference_kickoff_email(
            str(SENDER_EMAIL),
            [self.args.datakind_notification_email],
            cc_email_list,
            MANDRILL_USERNAME,
            MANDRILL_PASSWORD,
        )

    def _export_csv_with_spark(
        self, df: pd.DataFrame, dest_dir: str, basename: str
    ) -> None:
        """
        Write school-facing inference CSV under ``{dest_dir}/{basename}/``.

        Uses pandas (not Spark) so we can emit Excel/Sheets text formulas that keep
        numeric-looking values left-aligned. Publish still picks up ``*.csv`` in
        that folder.
        """
        os.makedirs(dest_dir, exist_ok=True)
        out_dir = os.path.join(dest_dir, basename)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        export_df = modeling.inference.format_dataframe_for_excel_csv(df)
        out_path = os.path.join(out_dir, f"{basename}.csv")
        export_df.to_csv(out_path, index=False, quoting=csv.QUOTE_ALL)
        logging.info("Exported CSV to %s", out_path)


# ------------------------------
# CLI
# ------------------------------
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Perform model inference for the SST pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--databricks_institution_name", type=str, required=True)
    parser.add_argument("--db_run_id", type=str, required=True)
    parser.add_argument("--DB_workspace", type=str, required=True)
    parser.add_argument("--job_root_dir", type=str, required=True)
    parser.add_argument("--config_file_path", type=str, required=True)
    parser.add_argument(
        "--schema_type",
        type=str,
        default="pdp",
        help="pdp | edvise | es | legacy — selects project config schema.",
    )
    parser.add_argument("--silver_volume_path", type=str, required=True)
    parser.add_argument("--datakind_notification_email", type=str, required=True)
    parser.add_argument(
        "--DK_CC_EMAIL",
        type=str,
        required=False,
        default="",
        help="Optional CC address for the inference kickoff email.",
    )
    parser.add_argument("--features_table_path", type=str, required=False)
    parser.add_argument("--ds_run_as", type=str, required=False)
    parser.add_argument(
        "--job_type", type=str, choices=["inference"], default="inference"
    )
    parser.add_argument(
        "--term_filter",
        type=str,
        default=None,
        help=(
            "Ignored by this script. Legacy: set on legacy_preprocessing instead. "
            "Retained so PDP/older job definitions that pass --term_filter keep parsing."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # # Optional schema hook (kept from your original)
    # try:
    #     if args.legacy_schemas_path:
    #         sys.path.append(args.legacy_schemas_path)
    #         import importlib

    #         _ = importlib.import_module(f"{args.databricks_institution_name}.schemas")
    #         logging.info("Running task with legacy schema")
    # except Exception:
    #     logging.info("Running task with default schema")

    task = ModelInferenceTask(args)
    # Best-effort: log which inference term(s) are configured/used.
    term_filter = None
    try:
        inf = getattr(task.cfg, "inference", None)
        terms = getattr(inf, "term", None) if inf is not None else None
        if terms is not None:
            term_filter = json.dumps(terms, default=str)
    except Exception:
        term_filter = None
    append_pipeline_run_event(
        catalog=args.DB_workspace,
        run_id=args.db_run_id,
        run_type="inference",
        event="started",
        institution_id=getattr(task.cfg, "institution_id", None),
        databricks_institution_name=getattr(args, "databricks_institution_name", None),
        term_filter=term_filter,
        payload={"config_file_path": getattr(args, "config_file_path", None)},
    )
    try:
        task.run()
        append_pipeline_run_event(
            catalog=args.DB_workspace,
            run_id=args.db_run_id,
            run_type="inference",
            event="completed",
            institution_id=getattr(task.cfg, "institution_id", None),
            databricks_institution_name=getattr(
                args, "databricks_institution_name", None
            ),
            term_filter=term_filter,
            model_run_id=getattr(task, "model_run_id", None),
            experiment_id=getattr(task, "model_experiment_id", None),
        )
    except Exception as e:
        append_pipeline_run_event(
            catalog=args.DB_workspace,
            run_id=args.db_run_id,
            run_type="inference",
            event="failed",
            institution_id=getattr(task.cfg, "institution_id", None),
            databricks_institution_name=getattr(
                args, "databricks_institution_name", None
            ),
            term_filter=term_filter,
            model_run_id=getattr(task, "model_run_id", None),
            experiment_id=getattr(task, "model_experiment_id", None),
            error_message=str(e),
        )
        raise
