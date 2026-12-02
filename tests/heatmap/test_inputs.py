"""Tests for heat map volume path helpers and config/threshold loading."""

from __future__ import annotations

import io
from types import SimpleNamespace
from unittest import mock

import pytest

from edvise.heatmap.inputs import (
    inference_output_csv_volume_path,
    read_classification_threshold_from_silver_volume,
    read_inference_output_csv,
    training_config_directory_volume_path,
)


def test_inference_output_csv_volume_path():
    path = inference_output_csv_volume_path(
        "dev_sst_02", "University of North Texas", 12345
    )
    assert path == (
        "/Volumes/dev_sst_02/uni_of_north_texas_gold/gold_volume/"
        "inference_jobs/12345/ext/inference_output/inference_output.csv"
    )


def test_training_config_directory_volume_path():
    path = training_config_directory_volume_path(
        "dev_sst_02", "University of North Texas", "mlflow-run-1"
    )
    assert path == (
        "/Volumes/dev_sst_02/uni_of_north_texas_silver/silver_volume/"
        "mlflow-run-1/training/"
    )


def test_read_inference_output_csv_downloads_and_parses():
    csv_bytes = (
        b"Support Score,Indicator_1_Name\n"
        b'="0.90",="dual enrollment"\n'
    )
    workspace = mock.Mock()
    workspace.files.download.return_value = SimpleNamespace(
        contents=io.BytesIO(csv_bytes)
    )

    df = read_inference_output_csv(
        workspace,
        catalog="dev_sst_02",
        institution_name="Test School",
        job_run_id="99",
    )
    assert list(df.columns) == ["Support Score", "Indicator_1_Name"]
    assert len(df) == 1
    workspace.files.download.assert_called_once()


def test_read_classification_threshold_from_config_toml():
    toml_text = b"""
institution_id = "test_school"
institution_name = "Test School"

[modeling.training]
classification_threshold = 0.60
"""
    workspace = mock.Mock()
    workspace.files.list_directory_contents.return_value = [
        SimpleNamespace(
            name="config.toml",
            path="/training/config.toml",
            is_directory=False,
        )
    ]
    workspace.files.download.return_value = SimpleNamespace(
        contents=io.BytesIO(toml_text)
    )
    fake_cfg = SimpleNamespace(
        modeling=SimpleNamespace(
            training=SimpleNamespace(classification_threshold=0.60)
        )
    )

    with mock.patch(
        "edvise.heatmap.inputs._load_project_config_class",
        return_value=SimpleNamespace(model_validate=mock.Mock(return_value=fake_cfg)),
    ):
        threshold = read_classification_threshold_from_silver_volume(
            workspace,
            catalog="dev_sst_02",
            institution_name="Test School",
            model_run_id="run-1",
            schema_type="pdp",
            training_directory="/training/",
        )
    assert threshold == pytest.approx(0.60)
