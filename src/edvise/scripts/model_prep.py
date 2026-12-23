"""Merge checkpoint, selection, and target data; cleanup; splits and sample weights.

Supports PDP and Edvise ES project configs. ``--schema_type`` selects the config
class (see :mod:`edvise.shared.schema_type`).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import typing as t

import pandas as pd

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

from edvise.shared.schema_type import project_config_class
from edvise.utils.academic_terms import (
    DEFAULT_FIRST_TERM_OF_YEAR,
    cohort_term_sort_ranks,
)
from edvise.dataio.read import read_config, read_parquet
from edvise.dataio.write import write_parquet
from edvise.feature_generation.cip_columns import (
    PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS,
    program_of_study_one_hot_cols,
)
from edvise.model_prep import cleanup_features as cleanup, training_params
from edvise.utils.drop_columns_safely import drop_columns_safely
from edvise.model_prep.target_associations import (
    compute_mutual_infos,
    compute_spearman_corrs,
    compute_target_assocs,
    compute_univariate_aucs,
    format_metric_table,
    suggest_force_include_cols,
)
from edvise.shared.logger import (
    init_file_logging,
    local_fs_path,
    resolve_run_path,
)
from edvise.shared.utils import cohort_pair_columns, feature_cleanup_for_schema
from edvise.shared.validation import is_boolean_like, require, warn_if
from edvise.utils.update_config import update_training_cohorts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logging.getLogger("py4j").setLevel(logging.WARNING)
LOGGER = logging.getLogger(__name__)


class ModelPrepTask:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        cfg_cls = project_config_class(args.schema_type)
        self.cfg = read_config(args.config_file_path, schema=cfg_cls)
        self.cleaner: cleanup.BaseCleanup = feature_cleanup_for_schema(args.schema_type)

    def merge_data(
        self,
        checkpoint_df: pd.DataFrame,
        target_df: pd.DataFrame,
        selected_students: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge checkpoint and target data for the selected students, with logging:
        1) Which selected students meet the checkpoint
        2) Which of those have target evaluable
        """
        # student id col is read in config
        student_id_col = self.cfg.student_id_col

        # Build a Series of selected IDs with the right column name to merge on
        selected_ids = pd.Series(selected_students.index, name=student_id_col)

        total_selected = selected_ids.shape[0]

        # Subset 1: selected students who meet the checkpoint
        df_checkpoint_ok = pd.merge(
            checkpoint_df,
            selected_ids,
            how="inner",
            on=student_id_col,
        )

        n_checkpoint_ok = df_checkpoint_ok[student_id_col].nunique()
        pct_checkpoint_ok = (
            (n_checkpoint_ok / total_selected * 100) if total_selected else 0.0
        )

        LOGGER.info(
            "Checkpoint subset: %d/%d criteria-selected students (%.2f%%) meet the checkpoint.",
            n_checkpoint_ok,
            total_selected,
            pct_checkpoint_ok,
        )

        # Subset 2: from those, who can have a target evaluated
        df_labeled = pd.merge(
            df_checkpoint_ok,
            target_df,
            how="inner",
            on=student_id_col,
        )

        require(
            not df_labeled.empty,
            "Merge produced 0 labeled rows (checkpoint ∩ selected ∩ target is empty).",
        )

        n_target_ok = df_labeled[student_id_col].nunique()
        base_for_target = max(n_checkpoint_ok, 1)  # avoid div by zero
        pct_target_ok = n_target_ok / base_for_target * 100

        LOGGER.info(
            "Target-evaluable subset: %d/%d criteria-selected and checkpoint-met students (%.2f%%) can have a target evaluated.",
            n_target_ok,
            n_checkpoint_ok,
            pct_target_ok,
        )
        return df_labeled

    def cleanup_features(self, df_labeled: pd.DataFrame) -> pd.DataFrame:
        df = self.cleaner.clean_up_labeled_dataset_cols_and_vals(
            df_labeled, cfg=self.cfg
        )
        # Drop raw categorical program columns at training time once their one-hot
        # columns are present. Kept out of shared BaseCleanup so inf_prep preserves
        # them for previously trained models that still expect the raw categorical.
        raw_program_drops = [
            col
            for col in PROGRAM_OF_STUDY_ONE_HOT_SOURCE_COLS
            if program_of_study_one_hot_cols(df.columns, sources=(col,))
        ]
        term_1_one_hot_drops = cleanup.redundant_term_1_program_one_hot_cols(
            df.columns
        )
        return drop_columns_safely(
            df, cols_to_drop=raw_program_drops + term_1_one_hot_drops
        )

    def apply_dataset_splits(self, df: pd.DataFrame) -> pd.DataFrame:
        preprocessing_cfg = self.cfg.preprocessing
        splits: t.Dict[str, float]

        if preprocessing_cfg is not None and preprocessing_cfg.splits is not None:
            splits = t.cast(t.Dict[str, float], preprocessing_cfg.splits)
        else:
            splits = {"train": 0.6, "test": 0.2, "validate": 0.2}

        if self.cfg.split_col is not None:
            split_col = self.cfg.split_col
        else:
            split_col = "split"

        df[split_col] = training_params.compute_dataset_splits(
            df,
            label_fracs=splits,
            seed=self.cfg.random_state,
            stratify_col=self.cfg.target_col,
        )
        LOGGER.info(
            "Dataset split distribution:\n%s",
            df[split_col].value_counts(normalize=True),
        )
        return df

    def apply_sample_weights(self, df: pd.DataFrame) -> pd.DataFrame:
        prep = self.cfg.preprocessing
        sample_class_weight = None
        if prep is not None and prep.sample_class_weight is not None:
            sample_class_weight = prep.sample_class_weight
        else:
            sample_class_weight = "balanced"
        if self.cfg.sample_weight_col is not None:
            sample_weight_col = self.cfg.sample_weight_col
        else:
            sample_weight_col = "sample_weight"

        df[sample_weight_col] = training_params.compute_sample_weights(
            df,
            target_col=self.cfg.target_col,
            class_weight=sample_class_weight,
        )
        LOGGER.info(
            "Sample weight distribution:\n%s",
            df[sample_weight_col].value_counts(normalize=True),
        )
        return df

    def log_target_feature_associations(self, pre: pd.DataFrame) -> None:
        """Log Spearman/AUC/MI/assoc vs target; suggest force_include (AUC-first)."""
        target_col = self.cfg.target_col
        if target_col not in pre.columns:
            LOGGER.warning(
                "Skipping target feature association logs; missing target column '%s'.",
                target_col,
            )
            return

        non_features = set(self.cfg.non_feature_cols)
        drop_cols = [c for c in non_features if c != target_col and c in pre.columns]
        feat = pre.drop(columns=drop_cols)
        LOGGER.info("Target association excludes: %s", drop_cols)

        corrs = compute_spearman_corrs(
            feat, target_col=target_col, exclude=non_features
        )
        aucs = compute_univariate_aucs(
            feat, target_col=target_col, exclude=non_features
        )
        mis = compute_mutual_infos(
            feat,
            target_col=target_col,
            exclude=non_features,
            random_state=self.cfg.random_state,
        )
        assocs = compute_target_assocs(
            feat, target_col=target_col, exclude=non_features
        )

        LOGGER.info(
            "Spearman corrs vs '%s' (top/bottom 10):\n%s\n...\n%s",
            target_col,
            corrs.head(10).to_string(),
            corrs.tail(10).to_string(),
        )
        LOGGER.info(
            "Univariate ROC AUC vs '%s' (top 10):\n%s",
            target_col,
            aucs.head(10).to_string(),
        )
        LOGGER.info(
            "Mutual information vs '%s' (top 10):\n%s",
            target_col,
            mis.head(10).to_string(),
        )
        LOGGER.info(
            "Pairwise associations vs '%s' (top 10):\n%s",
            target_col,
            assocs.head(10).to_string(),
        )
        LOGGER.info(
            "Multi-metric top features:\n%s",
            format_metric_table(
                aucs,
                mis,
                corrs.abs().sort_values(ascending=False),
                assocs,
                labels=["auc", "mi", "abs_spearman", "assoc"],
            ),
        )
        LOGGER.info(
            "suggest force including: %s",
            suggest_force_include_cols(
                corrs,
                aucs,
                mis=mis,
                assocs=assocs,
                exclude=non_features,
                skip_cumulative=getattr(
                    getattr(self.cfg.preprocessing, "target", None), "type_", None
                )
                == "retention",
            ),
        )

    def run(self):
        # Ensure correct folder: training or inference
        current_run_path = resolve_run_path(
            self.args, self.cfg, self.args.silver_volume_path
        )

        # Ensure local run path exists
        local_run_path = local_fs_path(current_run_path)
        os.makedirs(local_run_path, exist_ok=True)

        # --- Load required inputs (DBFS-safe) ---
        ckpt_path = os.path.join(current_run_path, "checkpoint.parquet")
        sel_path = os.path.join(current_run_path, "selected_students.parquet")
        ckpt_path_local = local_fs_path(ckpt_path)
        sel_path_local = local_fs_path(sel_path)

        if not os.path.exists(ckpt_path_local):
            raise FileNotFoundError(
                f"Missing checkpoint.parquet at: {ckpt_path} (local: {ckpt_path_local})"
            )
        if not os.path.exists(sel_path_local):
            raise FileNotFoundError(
                f"Missing selected_students.parquet at: {sel_path} (local: {sel_path_local})"
            )

        selected_students = read_parquet(sel_path_local)
        LOGGER.info(
            "Loaded selected_students.parquet with shape %s",
            getattr(selected_students, "shape", None),
        )
        checkpoint_df = read_parquet(ckpt_path_local)
        LOGGER.info(
            "Loaded checkpoint.parquet with shape %s",
            getattr(checkpoint_df, "shape", None),
        )

        # target.parquet may be absent during inference; handle gracefully
        target_df = None
        target_path = os.path.join(current_run_path, "target.parquet")
        target_path_local = local_fs_path(target_path)
        if os.path.exists(target_path_local):
            try:
                target_df = read_parquet(target_path_local)
                LOGGER.info(
                    "Loaded target.parquet with shape %s",
                    getattr(target_df, "shape", None),
                )
            except Exception as e:
                LOGGER.warning(
                    "target.parquet present but failed to read (%s); proceeding without targets.",
                    e,
                )

        # Merge & preprocess
        if target_df is not None:
            df_labeled = self.merge_data(checkpoint_df, target_df, selected_students)
            cohort_pair = cohort_pair_columns(df_labeled)
            if cohort_pair is not None:
                cy, ct = cohort_pair
                cohort_counts = (
                    df_labeled[[cy, ct]].value_counts(dropna=False).sort_index()
                )
                logging.info(
                    "Cohort breakdown (%s, %s) (counts):\n%s",
                    cy,
                    ct,
                    cohort_counts.to_string(),
                )
                cohort_target_counts = (
                    df_labeled[[cy, ct, self.cfg.target_col]]
                    .value_counts(dropna=False)
                    .sort_index()
                )
                logging.info(
                    "Cohort × target breakdown (counts):\n%s",
                    cohort_target_counts.to_string(),
                )

                logging.info("Updating training cohorts in config")

                training_cohorts = (
                    df_labeled[[ct, cy]]
                    .dropna()
                    .astype(str)
                    .agg(" ".join, axis=1)
                    .str.lower()
                    .unique()
                    .tolist()
                )
                preproc = getattr(self.cfg, "preprocessing", None)
                features = (
                    getattr(preproc, "features", None) if preproc is not None else None
                )
                first_term = (
                    features.first_term_of_year
                    if features is not None
                    else DEFAULT_FIRST_TERM_OF_YEAR
                )
                term_order = cohort_term_sort_ranks(first_term)

                def _cohort_sort_key(x: str) -> tuple[int, int]:
                    parts = x.split()
                    term_key = parts[0].lower() if parts else ""
                    year_part = parts[1].split("-")[0] if len(parts) > 1 else "0"
                    try:
                        y = int(year_part)
                    except ValueError:
                        y = 0
                    return (y, term_order.get(term_key, 99))

                training_cohorts = sorted(training_cohorts, key=_cohort_sort_key)

                if training_cohorts:
                    update_training_cohorts(
                        config_path=self.args.config_file_path,
                        training_cohorts=training_cohorts,
                        extra_save_paths=[
                            os.path.join(current_run_path, self.args.config_file_name)
                        ],
                    )
                else:
                    logging.info("There are no cohorts selected for training.")
            else:
                LOGGER.warning(
                    "No PDP (cohort, cohort_term) or Edvise (entry_year, entry_term) "
                    "columns on labeled frame; skipping cohort logging and training cohort "
                    "config update."
                )

            df_preprocessed = self.cleanup_features(df_labeled)
            # Splits/weights require targets; only apply when present
            df_preprocessed = self.apply_dataset_splits(df_preprocessed)
            df_preprocessed = self.apply_sample_weights(df_preprocessed)
            out_name = "preprocessed.parquet"

            require(
                not df_preprocessed.empty,
                "preprocessed.parquet is empty after cleanup/splits/weights.",
            )

            # Must-have columns
            require(
                self.cfg.target_col in df_preprocessed.columns,
                f"Missing target column '{self.cfg.target_col}' in preprocessed dataset.",
            )
            require(
                is_boolean_like(df_preprocessed[self.cfg.target_col]),
                "Target column is not boolean-like after preprocessing.",
            )

            # Degenerate target (warn)
            vc = df_preprocessed[self.cfg.target_col].value_counts(dropna=False)
            warn_if(
                len(vc) == 1,
                f"Target is degenerate after preprocessing (all {vc.index[0]}).",
            )

            # Split sanity
            split_col = self.cfg.split_col or "split"
            require(
                split_col in df_preprocessed.columns,
                f"Missing split column '{split_col}' after apply_dataset_splits.",
            )
            split_fracs = df_preprocessed[split_col].value_counts(
                normalize=True, dropna=False
            )
            warn_if(
                split_fracs.min() < 0.05,
                f"One split has <5% of rows: {split_fracs.to_dict()}",
            )

            # Sample weight sanity
            sw_col = self.cfg.sample_weight_col or "sample_weight"
            require(
                sw_col in df_preprocessed.columns,
                f"Missing sample weight column '{sw_col}' after apply_sample_weights.",
            )
            require(
                (df_preprocessed[sw_col] > 0).all(), "Sample weights must be positive."
            )

            LOGGER.info(
                "Merged target.parquet with selected_students.parquet and checkpoint.parquet into preprocessed.parquet"
            )
            LOGGER.info(
                "preprocessed.parquet with shape %s",
                getattr(df_preprocessed, "shape", None),
            )
            tgt = self.cfg.target_col
            target_counts = df_preprocessed[tgt].value_counts(dropna=False)
            logging.info("Target breakdown (counts):\n%s", target_counts.to_string())

            target_percents = df_preprocessed[tgt].value_counts(
                normalize=True, dropna=False
            )
            logging.info(
                "Target breakdown (percents):\n%s", target_percents.to_string()
            )
            self.log_target_feature_associations(df_preprocessed)
        else:
            # Unlabeled path (e.g., inference): merge only checkpoint + selected students, then cleanup
            student_id_col = self.cfg.student_id_col
            df_unlabeled = pd.merge(
                checkpoint_df,
                pd.Series(selected_students.index, name=student_id_col),
                how="inner",
                on=student_id_col,
            )
            df_preprocessed = self.cleanup_features(df_unlabeled)
            out_name = "preprocessed_unlabeled.parquet"

        require(
            not df_preprocessed.empty, f"Refusing to write empty output: {out_name}"
        )

        # Write output using custom function
        out_path = os.path.join(current_run_path, out_name)
        write_parquet(
            df_preprocessed,
            file_path=local_fs_path(out_path),
            index=False,
            overwrite=True,
            verbose=True,
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Model preparation for SST pipeline (PDP or Edvise ES)."
    )
    parser.add_argument("--silver_volume_path", type=str, required=True)
    parser.add_argument("--config_file_path", type=str, required=True)
    parser.add_argument(
        "--schema_type",
        type=str,
        default="pdp",
        help="pdp | edvise | es — selects PDP vs ES project config schema.",
    )
    parser.add_argument("--db_run_id", type=str, required=False)
    parser.add_argument(
        "--job_type", type=str, choices=["training", "inference"], required=False
    )
    parser.add_argument("--config_file_name", type=str, required=True)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    if not getattr(args, "job_type", None):
        args.job_type = "training"
        logging.info("No --job_type passed; defaulting to job_type='training'.")
    task = ModelPrepTask(args)
    # Attach per-run file logging (log lives under resolved run folder)
    log_path = init_file_logging(
        args,
        task.cfg,
        logger_name=__name__,
        log_file_name="model_prep.log",
    )
    task.run()
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:
            pass
    logging.shutdown()
