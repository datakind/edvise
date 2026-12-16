import pytest

from edvise.modeling import performance_selection as ps


def test_feature_engine_pin_reads_pyproject() -> None:
    assert ps._pinned_feature_engine_version() == "1.9.4"


def test_feature_engine_pin_requires_an_exact_dependency() -> None:
    assert (
        ps._pin_from_requirements(["numpy==1.26.4", "feature-engine==1.9.4"]) == "1.9.4"
    )
    assert ps._pin_from_requirements(["feature-engine~=1.9.4"]) is None


def test_feature_engine_pin_missing_pyproject_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    module = tmp_path / "performance_selection.py"
    module.write_text("")
    monkeypatch.setattr(ps, "__file__", str(module))
    with pytest.raises(RuntimeError, match="do not pin feature-engine"):
        ps._pinned_feature_engine_version()
