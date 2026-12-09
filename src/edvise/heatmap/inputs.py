"""Load inference-output CSV and training-config threshold for heat map endpoints."""

from __future__ import annotations

import importlib.util
import io
import logging
import typing as t
from pathlib import Path

import pandas as pd

try:
    import tomllib  # type: ignore
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib  # noqa: F401

if t.TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

LOGGER = logging.getLogger(__name__)

_DATABRICKSIFY_INST_NAME: t.Callable[[str], str] | None = None


def _databricksify_inst_name(inst_name: str) -> str:
    """Load institution slug helper without importing heavy ``edvise.utils`` package init."""
    global _DATABRICKSIFY_INST_NAME
    if _DATABRICKSIFY_INST_NAME is None:
        module_path = (
            Path(__file__).resolve().parents[1] / "utils" / "institution_naming.py"
        )
        spec = importlib.util.spec_from_file_location(
            "edvise_heatmap_institution_naming", module_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load institution naming module from {module_path}"
            )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _DATABRICKSIFY_INST_NAME = module.databricksify_inst_name
    return _DATABRICKSIFY_INST_NAME(inst_name)


def inference_output_csv_volume_path(
    catalog: str,
    institution_name: str,
    job_run_id: str | int,
) -> str:
    """
    UC volume path for a run's school-facing inference_output.csv.

    Matches ``inference_h2o`` ``--job_root_dir`` / publish layout:
    ``/Volumes/{catalog}/{inst}_gold/gold_volume/inference_jobs/{job_run_id}/ext/inference_output/inference_output.csv``
    """
    catalog_name = catalog.strip()
    inst_slug = _databricksify_inst_name(institution_name)
    run_id = str(job_run_id).strip()
    if not catalog_name or not inst_slug or not run_id:
        raise ValueError(
            "catalog, institution_name, and job_run_id are required to resolve "
            "inference_output.csv"
        )
    return (
        f"/Volumes/{catalog_name}/{inst_slug}_gold/gold_volume/"
        f"inference_jobs/{run_id}/ext/inference_output/inference_output.csv"
    )


def training_config_directory_volume_path(
    catalog: str,
    institution_name: str,
    model_run_id: str,
) -> str:
    """
    UC silver volume training directory for a model run.

    ``/Volumes/{catalog}/{inst}_silver/silver_volume/{model_run_id}/training/``
    """
    catalog_name = catalog.strip()
    inst_slug = _databricksify_inst_name(institution_name)
    run_id = str(model_run_id).strip()
    if not catalog_name or not inst_slug or not run_id:
        raise ValueError(
            "catalog, institution_name, and model_run_id are required to resolve "
            "the training config directory"
        )
    return (
        f"/Volumes/{catalog_name}/{inst_slug}_silver/silver_volume/{run_id}/training/"
    )


def _download_volume_bytes(workspace: WorkspaceClient, volume_path: str) -> bytes:
    response = workspace.files.download(volume_path)
    stream = getattr(response, "contents", None)
    if stream is None:
        raise FileNotFoundError(
            f"Databricks download returned no contents: {volume_path}"
        )
    raw = stream.read()
    if isinstance(raw, str):
        return raw.encode("utf-8")
    return bytes(raw)


def read_inference_output_csv(
    workspace: WorkspaceClient,
    *,
    catalog: str,
    institution_name: str,
    job_run_id: str | int,
    volume_path: str | None = None,
) -> pd.DataFrame:
    """Download and parse ``inference_output.csv`` for an inference job run."""
    path = volume_path or inference_output_csv_volume_path(
        catalog, institution_name, job_run_id
    )
    LOGGER.info("Reading inference output CSV from %s", path)
    raw = _download_volume_bytes(workspace, path)
    try:
        return pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise ValueError(
            f"Could not parse inference_output.csv at {path}: {exc}"
        ) from exc


def _select_training_config_path(
    workspace: WorkspaceClient,
    training_directory: str,
) -> str:
    try:
        entries = list(workspace.files.list_directory_contents(training_directory))
    except Exception as exc:
        raise FileNotFoundError(
            f"Could not list training config directory: {training_directory}"
        ) from exc

    toml_entries = [
        (entry.name, entry.path)
        for entry in entries
        if entry.path is not None
        and not entry.is_directory
        and entry.name is not None
        and entry.name.lower().endswith(".toml")
    ]
    config_entries = [
        entry for entry in toml_entries if entry[0].lower() == "config.toml"
    ]
    if len(config_entries) == 1:
        return config_entries[0][1]
    if not config_entries and len(toml_entries) == 1:
        return toml_entries[0][1]
    raise FileNotFoundError(
        f"Expected one training config TOML in {training_directory}; "
        f"found {len(toml_entries)}"
    )


def _load_project_config_class(schema_type: str) -> t.Any:
    """Late-import schema config class to keep this module lightweight."""
    from edvise.shared.schema_type import project_config_class

    return project_config_class(schema_type)


def read_classification_threshold_from_silver_volume(
    workspace: WorkspaceClient,
    *,
    catalog: str,
    institution_name: str,
    model_run_id: str,
    schema_type: str,
    training_directory: str | None = None,
) -> float:
    """
    Read ``modeling.training.classification_threshold`` from the model run's
    training config on the silver volume.
    """
    directory = training_directory or training_config_directory_volume_path(
        catalog, institution_name, model_run_id
    )
    config_path = _select_training_config_path(workspace, directory)
    raw = _download_volume_bytes(workspace, config_path)
    try:
        data = tomllib.loads(raw.decode("utf-8"))
        cfg = _load_project_config_class(schema_type).model_validate(data)
    except (UnicodeDecodeError, tomllib.TOMLDecodeError, ValueError) as exc:
        raise ValueError(
            f"Training config at {config_path} failed validation for "
            f"schema_type={schema_type!r}: {exc}"
        ) from exc

    if cfg.modeling is None or cfg.modeling.training is None:
        raise ValueError(
            f"Training config at {config_path} is missing modeling.training"
        )
    return float(cfg.modeling.training.classification_threshold)


def build_workspace_client(
    *,
    host: str,
    google_service_account: str | None = None,
) -> WorkspaceClient:
    """Create a Databricks WorkspaceClient for volume file access."""
    from databricks.sdk import WorkspaceClient

    kwargs: dict[str, t.Any] = {"host": host}
    if google_service_account:
        kwargs["google_service_account"] = google_service_account
    return WorkspaceClient(**kwargs)
