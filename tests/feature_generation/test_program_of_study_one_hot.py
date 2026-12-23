from types import SimpleNamespace

import pandas as pd
import pytest

from edvise.configs.es import FeatureSelectionConfig as ESFeatureSelectionConfig
from edvise.configs.pdp import FeatureSelectionConfig as PDPFeatureSelectionConfig
from edvise.dataio.read import read_features_table
from edvise.feature_generation.cip_columns import (
    canonical_cip_code,
    canonicalize_cip_program_columns,
    normalize_program_of_study_value,
    one_hot_encode_program_of_study_columns,
)
from edvise.feature_generation.shared import extract_short_cip_code
from edvise.model_prep.cleanup_features import (
    PDPCleanup,
    redundant_term_1_program_one_hot_cols,
)
from edvise.modeling.feature_selection import (
    MIN_PROGRAM_ONE_HOT_SUPPORT,
    select_features,
)
from edvise.modeling.h2o_ml.imputation import SklearnImputerWrapper
from edvise.modeling.inference import (
    _get_mapped_feature_name,
    is_feature_defined_in_table,
)
from edvise.scripts.model_prep import ModelPrepTask
from edvise.scripts.predictions_h2o import (
    _backfill_missing_program_one_hot_cols,
    align_features,
)


def _encoded_program_support_df() -> pd.DataFrame:
    programs = ["13.1202"] * 91 + ["52.0301"] * 8 + ["26.0101"] * 1
    df = pd.DataFrame(
        {
            "student_id": [f"s{i}" for i in range(len(programs))],
            "term_program_of_study": programs,
        }
    )
    return one_hot_encode_program_of_study_columns(df).drop(
        columns=["term_program_of_study"]
    )


class TestNormalizeProgramOfStudyValue:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("131202.0", "13_1202"),
            ("131202", "13_1202"),
            ("13.1202", "13_1202"),
            ("13.0", "13"),
            ("13", "13"),
            ("52.03", "52_03"),
            ("30104.0", "03_0104"),
            ("30104", "03_0104"),
            ("03.0104", "03_0104"),
            ("10102.0", "01_0102"),
            ("3.0104", "03_0104"),
            ("Nursing - BS", "nursing_bs"),
            ("Nursing (BS)", "nursing_bs"),
            ("  Business Admin  ", "business_admin"),
        ],
    )
    def test_canonicalizes_cip_and_free_text(self, raw: str, expected: str) -> None:
        assert normalize_program_of_study_value(raw) == expected

    @pytest.mark.parametrize("raw", [None, pd.NA, float("nan"), "", "   "])
    def test_returns_none_for_missing_or_blank(self, raw: object) -> None:
        assert normalize_program_of_study_value(raw) is None


class TestOneHotEncodeProgramOfStudyColumns:
    def test_pads_leading_zero_cip_variants_into_one_column(self) -> None:
        df = pd.DataFrame(
            {"term_program_of_study": ["30104.0", "30104", "03.0104", "52.0301"]}
        )
        out = one_hot_encode_program_of_study_columns(df)

        assert "term_program_of_study_is_03_0104" in out.columns
        assert "term_program_of_study_is_30104" not in out.columns
        assert out["term_program_of_study_is_03_0104"].tolist() == [
            True,
            True,
            True,
            False,
        ]

    def test_canonical_cip_restores_area_from_leading_zero_codes(self) -> None:
        assert canonical_cip_code("30104.0") == "03.0104"
        df = canonicalize_cip_program_columns(
            pd.DataFrame({"term_program_of_study": ["30104.0", "520301.0", pd.NA]})
        )
        assert df["term_program_of_study"].tolist()[:2] == ["03.0104", "52.0301"]
        assert extract_short_cip_code(df["term_program_of_study"]).tolist()[:2] == [
            "03",
            "52",
        ]
        family = canonicalize_cip_program_columns(
            pd.DataFrame({"term_program_of_study": ["13.0", "13"]})
        )
        assert family["term_program_of_study"].tolist() == ["13.0", "13.0"]
        assert extract_short_cip_code(family["term_program_of_study"]).tolist() == [
            "13",
            "13",
        ]

    def test_merges_cip_variants_into_single_column(self) -> None:
        df = pd.DataFrame(
            {
                "term_program_of_study": ["131202.0", "131202", "13.1202", "52.0301"],
            }
        )
        out = one_hot_encode_program_of_study_columns(df)

        assert "term_program_of_study_is_13_1202" in out.columns
        assert "term_program_of_study_is_52_0301" in out.columns
        assert "term_program_of_study_is_missing" in out.columns
        assert out["term_program_of_study_is_13_1202"].tolist() == [
            True,
            True,
            True,
            False,
        ]
        assert out["term_program_of_study_is_52_0301"].tolist() == [
            False,
            False,
            False,
            True,
        ]
        assert out["term_program_of_study_is_missing"].tolist() == [
            False,
            False,
            False,
            False,
        ]
        assert str(out["term_program_of_study_is_13_1202"].dtype) == "boolean"

    def test_merges_free_text_punctuation_variants_without_duplicates(self) -> None:
        df = pd.DataFrame(
            {
                "declared_major_at_entry": [
                    "Nursing - BS",
                    "Nursing (BS)",
                    "Computer Science",
                ],
            }
        )
        out = one_hot_encode_program_of_study_columns(df)

        assert out.columns.is_unique
        assert "declared_major_at_entry_is_nursing_bs" in out.columns
        assert "declared_major_at_entry_is_computer_science" in out.columns
        assert out["declared_major_at_entry_is_nursing_bs"].tolist() == [
            True,
            True,
            False,
        ]

    def test_all_null_column_emits_only_is_missing(self) -> None:
        df = pd.DataFrame(
            {
                "term_program_of_study": pd.Series([pd.NA, None, ""], dtype="object"),
            }
        )
        out = one_hot_encode_program_of_study_columns(df)

        one_hot_cols = [
            c for c in out.columns if c.startswith("term_program_of_study_is_")
        ]
        assert one_hot_cols == ["term_program_of_study_is_missing"]
        assert out["term_program_of_study_is_missing"].tolist() == [True, True, True]

    def test_high_missingness_survives_feature_selection_and_sparse_dropped(self) -> None:
        # 52% missing (> MAX_INCOMPLETE_THRESHOLD=0.2), 1 common program, 1 rare (<1%)
        n_total = 200
        programs = (
            [pd.NA] * 104  # 52% missing
            + ["13.1202"] * 95  # 47.5%
            + ["99.9999"] * 1  # 0.5% (< 1% -> dropped by low variance)
        )
        df = pd.DataFrame(
            {
                "student_id": [f"s{i}" for i in range(n_total)],
                "term_program_of_study": programs,
            }
        )
        encoded = one_hot_encode_program_of_study_columns(df).drop(
            columns=["term_program_of_study"]
        )
        selected = select_features(
            encoded,
            non_feature_cols=["student_id"],
            collinear_threshold=None,
        )

        assert "term_program_of_study_is_13_1202" in selected.columns
        assert "term_program_of_study_is_missing" in selected.columns
        assert "term_program_of_study_is_99_9999" not in selected.columns

    def test_programs_below_two_percent_support_are_dropped(self) -> None:
        selected = select_features(
            _encoded_program_support_df(),
            non_feature_cols=["student_id"],
            collinear_threshold=None,
        )

        assert "term_program_of_study_is_13_1202" in selected.columns
        assert "term_program_of_study_is_52_0301" in selected.columns
        assert "term_program_of_study_is_26_0101" not in selected.columns


class TestProgramOneHotSupportConfig:
    @pytest.mark.parametrize(
        "config_cls", [PDPFeatureSelectionConfig, ESFeatureSelectionConfig]
    )
    def test_default_matches_feature_selection_constant(self, config_cls) -> None:
        assert config_cls().program_one_hot_min_support == MIN_PROGRAM_ONE_HOT_SUPPORT

    @pytest.mark.parametrize(
        "config_cls", [PDPFeatureSelectionConfig, ESFeatureSelectionConfig]
    )
    @pytest.mark.parametrize("value", [-0.01, 1.5])
    def test_rejects_out_of_range(self, config_cls, value: float) -> None:
        with pytest.raises(ValueError):
            config_cls(program_one_hot_min_support=value)

    @pytest.mark.parametrize(
        "config_cls", [PDPFeatureSelectionConfig, ESFeatureSelectionConfig]
    )
    def test_config_override_flows_into_select_features(self, config_cls) -> None:
        fs_cfg = config_cls(collinear_threshold=None, program_one_hot_min_support=0.1)
        selected = select_features(
            _encoded_program_support_df(),
            non_feature_cols=["student_id"],
            **fs_cfg.model_dump(),
        )

        assert "term_program_of_study_is_13_1202" in selected.columns
        assert "term_program_of_study_is_52_0301" not in selected.columns


class TestRedundantTerm1ProgramOneHotCols:
    def test_drops_term_1_when_year_1_has_program_columns(self) -> None:
        cols = [
            "program_of_study_term_1_is_49_0102",
            "program_of_study_term_1_is_missing",
            "program_of_study_year_1_is_49_0102",
            "program_of_study_year_1_is_missing",
            "term_program_of_study_is_49_0102",
        ]
        assert redundant_term_1_program_one_hot_cols(cols) == [
            "program_of_study_term_1_is_49_0102",
            "program_of_study_term_1_is_missing",
        ]

    def test_keeps_term_1_when_year_1_has_only_missing_flag(self) -> None:
        cols = [
            "program_of_study_term_1_is_49_0102",
            "program_of_study_term_1_is_missing",
            "program_of_study_year_1_is_missing",
        ]
        assert redundant_term_1_program_one_hot_cols(cols) == []

    def test_keeps_term_1_without_year_1_columns(self) -> None:
        cols = [
            "program_of_study_term_1_is_49_0102",
            "program_of_study_term_1_is_missing",
        ]
        assert redundant_term_1_program_one_hot_cols(cols) == []

    def test_model_prep_cleanup_drops_term_1_and_raw_program_columns(self) -> None:
        task = ModelPrepTask.__new__(ModelPrepTask)
        task.cleaner = PDPCleanup()
        task.cfg = SimpleNamespace(
            preprocessing=SimpleNamespace(
                checkpoint=SimpleNamespace(
                    type_="first_at_num_credits_earned", n=None
                )
            )
        )
        df = pd.DataFrame(
            {
                "student_id": ["s1"],
                "year_of_enrollment_at_cohort_inst": [1],
                "cumnum_terms_enrolled": [2],
                "program_of_study_term_1": ["49.0102"],
                "program_of_study_term_1_is_49_0102": pd.Series(
                    [True], dtype="boolean"
                ),
                "program_of_study_term_1_is_missing": pd.Series(
                    [False], dtype="boolean"
                ),
                "program_of_study_year_1": ["49.0102"],
                "program_of_study_year_1_is_49_0102": pd.Series(
                    [True], dtype="boolean"
                ),
                "program_of_study_year_1_is_missing": pd.Series(
                    [False], dtype="boolean"
                ),
            }
        )
        cleaned = task.cleanup_features(df)

        assert [c for c in cleaned.columns if "program_of_study" in c] == [
            "program_of_study_year_1_is_49_0102",
            "program_of_study_year_1_is_missing",
        ]

    def test_model_prep_cleanup_keeps_term_1_at_nth_1(self) -> None:
        task = ModelPrepTask.__new__(ModelPrepTask)
        task.cleaner = PDPCleanup()
        task.cfg = SimpleNamespace(
            preprocessing=SimpleNamespace(
                checkpoint=SimpleNamespace(type_="nth", n=1)
            )
        )
        df = pd.DataFrame(
            {
                "student_id": ["s1"],
                "year_of_enrollment_at_cohort_inst": [1],
                "cumnum_terms_enrolled": [2],
                "program_of_study_term_1": ["49.0102"],
                "program_of_study_term_1_is_49_0102": pd.Series(
                    [True], dtype="boolean"
                ),
                "program_of_study_year_1": ["49.0102"],
                "program_of_study_year_1_is_49_0102": pd.Series(
                    [True], dtype="boolean"
                ),
            }
        )
        cleaned = task.cleanup_features(df)

        assert "program_of_study_term_1_is_49_0102" in cleaned.columns
        assert "program_of_study_year_1_is_49_0102" not in cleaned.columns


class TestCleanupAndInferenceAlignment:
    def test_early_checkpoint_drops_snapshot_one_hot_columns(self) -> None:
        cfg = SimpleNamespace(
            preprocessing=SimpleNamespace(
                checkpoint=SimpleNamespace(type_="first_within_cohort", n=None)
            )
        )
        df = pd.DataFrame(
            {
                "student_id": ["s1"],
                "program_of_study_term_1": ["13.1202"],
                "program_of_study_term_1_is_13_1202": pd.Series(
                    [True], dtype="boolean"
                ),
                "program_of_study_term_1_is_missing": pd.Series(
                    [False], dtype="boolean"
                ),
                "term_program_of_study": ["13.1202"],
                "term_program_of_study_is_13_1202": pd.Series([True], dtype="boolean"),
            }
        )
        cleaned = PDPCleanup().clean_up_labeled_dataset_cols_and_vals(df, cfg=cfg)

        assert "program_of_study_term_1" not in cleaned.columns
        assert "program_of_study_term_1_is_13_1202" not in cleaned.columns
        assert "program_of_study_term_1_is_missing" not in cleaned.columns
        # Shared BaseCleanup keeps raw term_program_of_study for legacy inference models
        assert "term_program_of_study" in cleaned.columns
        assert "term_program_of_study_is_13_1202" in cleaned.columns

    def test_backfill_handles_missing_training_program_and_ignores_unseen(self) -> None:
        df_train = pd.DataFrame(
            {
                "term_program_of_study_is_13_1202": pd.Series(
                    [True, False, False], dtype="boolean"
                ),
                "term_program_of_study_is_52_0301": pd.Series(
                    [False, True, False], dtype="boolean"
                ),
                "term_program_of_study_is_missing": pd.Series(
                    [False, False, True], dtype="boolean"
                ),
            }
        )
        imp = SklearnImputerWrapper()
        imp.fit(df_train)

        # Inference cohort has an unseen program (24_0101) and is missing 52_0301
        df_inf = pd.DataFrame(
            {
                "student_id": ["s1", "s2"],
                "term_program_of_study_is_13_1202": pd.Series(
                    [True, False], dtype="boolean"
                ),
                "term_program_of_study_is_24_0101": pd.Series(
                    [False, True], dtype="boolean"
                ),
                "term_program_of_study_is_missing": pd.Series(
                    [False, False], dtype="boolean"
                ),
            }
        )
        df_inf_aligned = _backfill_missing_program_one_hot_cols(
            df_inf, imp.input_feature_names
        )
        transformed = imp.transform(df_inf_aligned)
        features_df, _ = align_features(
            transformed, list(df_train.columns), "student_id"
        )

        assert "term_program_of_study_is_52_0301" in features_df.columns
        assert features_df["term_program_of_study_is_52_0301"].tolist() == [
            False,
            False,
        ]
        assert "term_program_of_study_is_24_0101" not in features_df.columns

    def test_backfill_does_not_fill_non_program_missing_columns(self) -> None:
        df_inf = pd.DataFrame({"term_program_of_study_is_13_1202": [True]})
        out = _backfill_missing_program_one_hot_cols(
            df_inf,
            ["term_program_of_study_is_13_1202", "term_is_pre_cohort"],
        )
        assert "term_is_pre_cohort" not in out.columns


class TestFeaturesTableEntries:
    @pytest.mark.parametrize(
        ("col", "expected_name"),
        [
            ("term_program_of_study_is_13_1202", "term program of study is '13 1202'"),
            ("term_program_of_study_is_missing", "term program of study is missing"),
            (
                "term_program_of_study_area_is_13",
                "term program of study area is '13'",
            ),
            (
                "term_program_of_study_area_is_missing",
                "term program of study area is missing",
            ),
            (
                "program_of_study_term_1_is_52_0301",
                "program of study term 1 is '52 0301'",
            ),
            (
                "program_of_study_term_1_is_03_0104",
                "program of study term 1 is '03 0104'",
            ),
            (
                "program_of_study_term_1_is_missing",
                "program of study term 1 is missing",
            ),
            (
                "program_of_study_year_1_is_52_0301",
                "program of study year 1 is '52 0301'",
            ),
            (
                "program_of_study_year_1_is_missing",
                "program of study year 1 is missing",
            ),
            (
                "declared_major_at_entry_is_nursing_bs",
                "declared major at entry is 'nursing bs'",
            ),
            (
                "declared_major_at_entry_is_missing",
                "declared major at entry is missing",
            ),
        ],
    )
    def test_all_program_one_hot_features_defined_in_table(
        self, col: str, expected_name: str
    ) -> None:
        ft = read_features_table("shared/assets/features_table.toml")
        assert is_feature_defined_in_table(col, ft)
        assert _get_mapped_feature_name(col, ft) == expected_name
