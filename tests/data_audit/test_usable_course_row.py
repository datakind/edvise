"""Usable course rows: MISSING counts as null before Edvise and PDP validation."""

import faker
import pandas as pd

from edvise.data_audit.schemas import (
    RawEdviseCourseDataSchema,
    RawPDPCourseDataSchema,
)
from edvise.data_audit.standardizer import ESCourseStandardizer
from edvise.dataio.read import read_raw_es_course_data, read_raw_pdp_course_data
from edvise.synth_generation.pdp import raw_course
from edvise.utils.data_cleaning import drop_course_rows_missing_identifiers

_FAKER = faker.Faker()
_FAKER.add_provider(raw_course.Provider)


def _edvise_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "learner_id": "s1",
        "academic_year": "2024-25",
        "academic_term": "Fall",
        "course_prefix": "MATH",
        "course_number": "101",
        "grade": "B",
        "course_credits_attempted": 3.0,
        "course_credits_earned": 3.0,
    }
    row.update(overrides)
    return row


def test_drop_course_rows_missing_identifiers_keeps_present_identifiers() -> None:
    df = pd.DataFrame(
        {
            "course_prefix": ["MATH", "ENG"],
            "course_number": ["101", "202"],
            "grade": ["A", "MISSING"],
        }
    )
    kept = drop_course_rows_missing_identifiers(df)
    assert kept is df
    assert kept["grade"].tolist() == ["A", "MISSING"]


def test_drop_course_rows_missing_identifiers_rejects_null_and_missing_text() -> None:
    df = pd.DataFrame(
        {
            "course_prefix": ["MATH", None, "MISSING", " missing ", "ENG", "HIST"],
            "course_number": ["101", "102", "103", "104", pd.NA, "Missing"],
            "learner_id": [
                "keep",
                "null-prefix",
                "missing-prefix",
                "padded",
                "null-num",
                "missing-num",
            ],
        },
        index=[4, 5, 6, 7, 8, 9],
    )
    original_prefix = df["course_prefix"].tolist()
    kept = drop_course_rows_missing_identifiers(df)
    assert kept["learner_id"].tolist() == ["keep"]
    assert kept.index.tolist() == [0]
    assert df["course_prefix"].tolist() == original_prefix


def test_drop_course_rows_missing_identifiers_leaves_frame_when_column_missing() -> (
    None
):
    """A missing identifier column is left for schema validation to report."""
    df = pd.DataFrame({"course_prefix": ["MATH"], "learner_id": ["s1"]})
    kept = drop_course_rows_missing_identifiers(df)
    assert kept is df


def test_course_schemas_require_non_null_identifiers() -> None:
    for schema_cls in (RawEdviseCourseDataSchema, RawPDPCourseDataSchema):
        schema = schema_cls.to_schema()
        assert schema.columns["course_prefix"].nullable is False
        assert schema.columns["course_number"].nullable is False


def test_edvise_validation_drops_missing_identifiers_before_standardizer() -> None:
    df = pd.DataFrame(
        [
            _edvise_row(),
            _edvise_row(learner_id="s2", course_prefix="MISSING"),
            _edvise_row(learner_id="s3", course_number=None),
            _edvise_row(learner_id="s4", course_prefix=" missing "),
        ]
    )
    validated = RawEdviseCourseDataSchema.validate(df, lazy=True)
    assert validated["learner_id"].tolist() == ["s1"]
    assert validated["course_prefix"].notna().all()
    assert validated["course_number"].notna().all()

    standardized = ESCourseStandardizer().standardize(validated)
    assert standardized["learner_id"].tolist() == ["s1"]
    assert standardized["course_prefix"].notna().all()
    assert standardized["course_number"].notna().all()


def test_edvise_validation_of_only_missing_identifiers_is_empty() -> None:
    df = pd.DataFrame([_edvise_row(course_prefix="MISSING", course_number="MISSING")])
    validated = RawEdviseCourseDataSchema.validate(df, lazy=True)
    assert validated.empty
    assert "course_prefix" in validated.columns


def test_pdp_validation_drops_null_and_missing_identifiers() -> None:
    record = _FAKER.raw_course_record(normalize_col_names=True)
    good = pd.DataFrame([record])
    null_prefix = good.copy()
    null_prefix["course_prefix"] = None
    missing_number = good.copy()
    missing_number["course_number"] = " MISSING "
    df = pd.concat([good, null_prefix, missing_number], ignore_index=True)

    validated = RawPDPCourseDataSchema.validate(df, lazy=True)
    assert len(validated) == 1
    assert validated["course_prefix"].notna().all()
    assert validated["course_number"].notna().all()
    assert validated["course_prefix"].astype("string").str.upper().ne("MISSING").all()
    assert validated["course_number"].astype("string").str.upper().ne("MISSING").all()


def test_pdp_validation_of_only_null_identifiers_is_empty() -> None:
    record = _FAKER.raw_course_record(normalize_col_names=True)
    df = pd.DataFrame([record])
    df["course_prefix"] = None
    df["course_number"] = None
    validated = RawPDPCourseDataSchema.validate(df, lazy=True)
    assert validated.empty
    assert "course_prefix" in validated.columns


def test_course_reads_drop_identifiers_before_school_converter(tmp_path) -> None:
    """School dataio converters still run, and only on rows with both identifiers."""
    seen: dict[str, list[str]] = {}

    def school_converter(df: pd.DataFrame) -> pd.DataFrame:
        seen["prefix"] = df["course_prefix"].astype("string").tolist()
        out = df.copy()
        out["course_number"] = out["course_number"].astype("string") + "-x"
        return out

    es_path = tmp_path / "es_course.csv"
    pd.DataFrame(
        [
            _edvise_row(),
            _edvise_row(learner_id="s2", course_prefix="MISSING"),
        ]
    ).to_csv(es_path, index=False)
    es_validated = read_raw_es_course_data(
        file_path=str(es_path),
        schema=RawEdviseCourseDataSchema,
        converter_func=school_converter,
    )
    assert seen["prefix"] == ["MATH"]
    assert es_validated["learner_id"].tolist() == ["s1"]
    assert es_validated["course_number"].astype("string").tolist() == ["101-x"]

    fixture = pd.read_csv(
        "tests/fixtures/raw_pdp_course_data.csv", dtype="string", nrows=1
    )
    missing = fixture.copy()
    missing["Course Prefix"] = "MISSING"
    pdp_path = tmp_path / "pdp_course.csv"
    pd.concat([fixture, missing], ignore_index=True).to_csv(pdp_path, index=False)
    pdp_validated = read_raw_pdp_course_data(
        file_path=str(pdp_path),
        schema=RawPDPCourseDataSchema,
        dttm_format="%Y%m%d",
        converter_func=school_converter,
    )
    assert seen["prefix"] == ["ABCD"]
    assert len(pdp_validated) == 1
    assert pdp_validated["course_number"].astype("string").tolist() == ["9999-x"]


def test_drop_course_rows_missing_identifiers_treats_missing_text() -> None:
    df = pd.DataFrame(
        {
            "student_id": ["a", "b", "c"],
            "course_prefix": ["MATH", "MISSING", "ENG"],
            "course_number": ["101", "201", None],
            "academic_year": ["2024-25", "2024-25", "2024-25"],
            "academic_term": ["Fall", "Fall", "Fall"],
        }
    )
    kept = drop_course_rows_missing_identifiers(df)
    assert kept["student_id"].tolist() == ["a"]
