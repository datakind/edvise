"""Schema coverage for classification_threshold_strategy."""

import pydantic as pyd
import pytest

from edvise.configs import es, legacy, pdp


@pytest.mark.parametrize(
    "training_cls",
    [pdp.TrainingConfig, es.TrainingConfig, legacy.TrainingConfig],
)
def test_classification_threshold_strategy_defaults_to_fixed(training_cls):
    cfg = training_cls(primary_metric="logloss")
    assert cfg.classification_threshold == 0.5
    assert cfg.classification_threshold_strategy == "fixed"
    assert cfg.classification_threshold_min_class_count == 1000


@pytest.mark.parametrize(
    "training_cls",
    [pdp.TrainingConfig, es.TrainingConfig, legacy.TrainingConfig],
)
@pytest.mark.parametrize("strategy", ["fixed", "youden_j"])
def test_classification_threshold_strategy_accepts_valid_values(training_cls, strategy):
    cfg = training_cls(
        primary_metric="logloss",
        classification_threshold=0.4,
        classification_threshold_strategy=strategy,
        classification_threshold_min_class_count=250,
    )
    assert cfg.classification_threshold_strategy == strategy
    assert cfg.classification_threshold == pytest.approx(0.4)
    assert cfg.classification_threshold_min_class_count == 250


@pytest.mark.parametrize(
    "training_cls",
    [pdp.TrainingConfig, es.TrainingConfig, legacy.TrainingConfig],
)
def test_classification_threshold_strategy_rejects_invalid(training_cls):
    with pytest.raises(pyd.ValidationError):
        training_cls(
            primary_metric="logloss",
            classification_threshold_strategy="maximize_auc",
        )


@pytest.mark.parametrize(
    "training_cls",
    [pdp.TrainingConfig, es.TrainingConfig, legacy.TrainingConfig],
)
def test_classification_threshold_min_class_count_rejects_zero(training_cls):
    with pytest.raises(pyd.ValidationError):
        training_cls(
            primary_metric="logloss",
            classification_threshold_min_class_count=0,
        )
