import logging
import typing as t
from collections.abc import Collection

import numpy as np
import pandas as pd
import sklearn.impute
from statsmodels.stats.outliers_influence import variance_inflation_factor

LOGGER = logging.getLogger(__name__)

# Max fraction of nulls allowed when keeping a feature. Config may set a stricter
# (lower) value; values above this cap are clamped for feature selection.
MAX_INCOMPLETE_THRESHOLD = 0.2
# Program one-hot columns below this share of True rows are dropped before
# variance and collinearity screening. Missing-program flags are kept.
MIN_PROGRAM_ONE_HOT_SUPPORT = 0.02
# Compared together so 0/1 matches True/False. Kept separate from labels so "1" is not a copy of 1.
_NUMBER_OR_BOOL = ("number", "boolean")
_CATEGORICAL = ("string", "category", "object")


def select_features(
    df: pd.DataFrame,
    *,
    non_feature_cols: t.Optional[list[str]] = None,
    force_include_cols: t.Optional[list[str]] = None,
    incomplete_threshold: float = MAX_INCOMPLETE_THRESHOLD,
    low_variance_threshold: float = 0.0,
    collinear_threshold: t.Optional[float] = 10.0,
    program_one_hot_min_support: float = MIN_PROGRAM_ONE_HOT_SUPPORT,
) -> pd.DataFrame:
    """
    Select features by dropping incomplete features, sparse program one-hot
    features, near-constant features, identical features, and variables with
    high correlations to others.

    Args:
        df: dataframe of features to select
        non_features_cols: list of column names that are not features and should not
            be run through the feature selection algorithm. For example, demographics, IDs, outcome variables, etc.
        force_include_cols: list of features to force include in the final dataset.
        incomplete_threshold: Threshold for determining incomplete features.
            Values above ``MAX_INCOMPLETE_THRESHOLD`` (0.2) are capped.
        low_variance_threshold: Deprecated and ignored. Kept so existing configs
            still load. A non-zero value logs a warning and does not change selection.
        collinear_threshold: Threshold for determining collinear features;
            if null, skip this selection step.
        program_one_hot_min_support: Min share of rows where a program-of-study
            one-hot column is True for it to be kept. Missing-program flags are
            always kept.

    Returns:
        df with non_features_cols, force_include_cols, and any other columns selected
        by the algorithms
    """
    LOGGER.info("selecting features ...")
    non_feature_cols = [c for c in (non_feature_cols or []) if c in df.columns]
    force_include_cols = force_include_cols or []
    if incomplete_threshold > MAX_INCOMPLETE_THRESHOLD:
        LOGGER.warning(
            "incomplete_threshold=%s exceeds max %s; capping for feature selection",
            incomplete_threshold,
            MAX_INCOMPLETE_THRESHOLD,
        )
        incomplete_threshold = MAX_INCOMPLETE_THRESHOLD
    LOGGER.info(
        "force including %s columns: %s", len(force_include_cols), force_include_cols
    )
    if low_variance_threshold != 0.0:
        LOGGER.warning(
            "low_variance_threshold=%s is deprecated and ignored",
            low_variance_threshold,
        )
    screened = (
        df.drop(columns=non_feature_cols + force_include_cols)
        .pipe(drop_incomplete_features, threshold=incomplete_threshold)
        .pipe(
            drop_sparse_program_one_hot_features,
            min_support=program_one_hot_min_support,
        )
        .pipe(drop_low_variance_features)
    )
    keep = set(screened.columns)
    keep.update(force_include_cols)
    df_selected = _columns_in_order(df, keep)
    if collinear_threshold is not None:
        for col in force_include_cols:
            if col not in df_selected.columns:
                raise ValueError(
                    f"force include column '{col}' was dropped during prior feature selection steps!"
                )
        df_selected = drop_duplicate_features(
            df_selected,
            force_include_cols=force_include_cols,
        )
        df_selected = drop_collinear_features_iteratively(
            df_selected,
            threshold=collinear_threshold,
            force_include_cols=force_include_cols,
        )

    selected_feature_cols = set(df_selected.columns)
    orig_feature_cols = set(df.columns) - set(non_feature_cols)
    LOGGER.info(
        "selected %s out of %s (%s%%) feature columns: %s",
        len(selected_feature_cols),
        len(orig_feature_cols),
        round(100.0 * len(selected_feature_cols) / len(orig_feature_cols), 1),
        selected_feature_cols,
    )
    return _columns_in_order(df, set(non_feature_cols) | selected_feature_cols)


def _columns_in_order(df: pd.DataFrame, names: Collection[str]) -> pd.DataFrame:
    return df.loc[:, [col for col in df.columns if col in names]]


def drop_incomplete_features(
    df: pd.DataFrame, *, threshold: float = 0.5
) -> pd.DataFrame:
    """
    Drop columns from dataframe that have at least ``threshold`` fraction of null values.

    Args:
        df
        threshold: Fraction of null values above which columns are deemed "incomplete"
            and dropped from ``df`` .

    Returns:
        ``df`` without the incomplete feature columns
    """
    frac_null = df.isna().sum(axis="index") / df.shape[0]
    incomplete_cols = frac_null.loc[frac_null.ge(threshold)].index.tolist()
    return _drop_logged(
        df,
        incomplete_cols,
        empty=f"no features found with a fraction of null values >= {threshold}",
        found="dropping %s incomplete features: %s",
    )


def drop_sparse_program_one_hot_features(
    df: pd.DataFrame,
    *,
    min_support: float = MIN_PROGRAM_ONE_HOT_SUPPORT,
) -> pd.DataFrame:
    """Drop program-of-study one-hot columns whose True share is below ``min_support``."""
    from edvise.feature_generation.cip_columns import (
        program_of_study_value_one_hot_cols,
    )

    drop_columns = [
        col
        for col in program_of_study_value_one_hot_cols(df.columns)
        if float(df[col].fillna(False).astype(bool).mean()) < min_support
    ]
    return _drop_logged(
        df,
        drop_columns,
        empty=f"no program one-hot features below support {min_support}",
        found="dropping %s sparse program one-hot features: %s",
    )


def drop_low_variance_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns where one value covers at least 99% of rows, on every dtype.

    A column whose most common value is under 99% of rows is kept. Nulls count
    in that row total.
    """
    # Lazy import: inference jobs load this module but do not select features.
    from feature_engine.selection import DropConstantFeatures

    if df.shape[1] == 0:
        return df
    selector = DropConstantFeatures(tol=0.99, missing_values="ignore")
    selector.fit(df)
    return _drop_logged(
        df,
        list(selector.features_to_drop_),
        empty="no near-constant features found",
        found="dropping %s near-constant features: %s",
    )


def drop_duplicate_features(
    df: pd.DataFrame,
    *,
    force_include_cols: t.Optional[Collection[str]] = None,
) -> pd.DataFrame:
    """
    Drop identical features, keeping a force-included column when one is in the group.

    Numeric and boolean columns are compared together, so a boolean that repeats a
    0/1 numeric column is removed. Categorical columns are compared together.
    Several matching force-included columns keep the earliest one in ``df``.
    """
    # Lazy import: inference jobs load this module but do not select features.
    from feature_engine.selection import DropDuplicateFeatures

    forced = set(force_include_cols or [])
    drop_columns: list[str] = []
    described: list[str] = []
    selector = DropDuplicateFeatures(missing_values="ignore")
    for include, cast in (
        (_NUMBER_OR_BOOL, "float64"),
        (_CATEGORICAL, "string"),
    ):
        columns = df.select_dtypes(include=include).columns.tolist()
        if len(columns) < 2:
            continue
        ordered = [col for col in columns if col in forced] + [
            col for col in columns if col not in forced
        ]
        selector.fit(df.loc[:, ordered].astype(cast))
        for group in selector.duplicated_feature_sets_:
            members = [col for col in ordered if col in group]
            kept, extras = members[0], members[1:]
            forced_extras = [col for col in extras if col in forced]
            if kept in forced and forced_extras:
                LOGGER.warning(
                    "Duplicate force-included columns found: keeping '%s', dropping: %s",
                    kept,
                    forced_extras,
                )
            drop_columns.extend(extras)
            described.extend(f"{col} (duplicate of {kept})" for col in extras)

    return _drop_logged(
        df,
        drop_columns,
        empty="no duplicate features found",
        found="dropping %s duplicate features: %s",
        detail=described,
    )


def _drop_logged(
    df: pd.DataFrame,
    columns: list[str],
    *,
    empty: str,
    found: str,
    detail: list[str] | None = None,
) -> pd.DataFrame:
    if not columns:
        LOGGER.info(empty)
        return df
    LOGGER.info(found, len(columns), detail if detail is not None else columns)
    return df.drop(columns=columns)


def drop_collinear_features_iteratively(
    df: pd.DataFrame,
    *,
    threshold: float = 10.0,
    force_include_cols: t.Optional[Collection[str]] = None,
) -> pd.DataFrame:
    """
    Use Variance Inflation Factor (VIF) to drop collinear features iteratively.

    The function takes the following steps:
    1. Selects only numeric features for VIF analysis
    2. Impute missing values - this is required by the variance_inflation_factor()
    function. Because we typically rely on default AutoML strategies for imputation,
    we expect to have null values in our data. TODO: we may want to revisit this
    decision if we want more consistent imputation between the VIF analysis and the
    modeling, perhaps deciding to do our own imputation prior to this VIF analysis.
    3. Find the highest VIF. If it is over threshold, it is considered too high and the
    feature is contributing to multicollinearity - we drop this feature.
    4. Repeat step 3 with the remaining features until there are no VIF >= threshold.

    Note: the function used, variance_inflation_factor(), does not take an
    intercept into account. See: https://github.com/statsmodels/statsmodels/issues/2376
    If we want to use a centered VIF rather than an uncentered VIF, we would need to add
    a constant columns to the features dataframe and then re-calculate VIF.

    Troubleshooting: if this hangs, try disabling mlflow logging:
        import mlflow
        mlflow.autolog(disable=True)

    Args:
        df
        threshold: Variance Inflaction Factor (VIF) above which columns are considered
            "multicollinear" and dropped from ``df`` . A VIF of 1 indicates no correlation
            with any other feature; a VIF of 10 is considered "very high" and contributing
            to multicollinearity.
        force_include_cols

    Returns:
        features not considered collinear according to a VIF threshold
    """
    np.seterr(divide="ignore", invalid="ignore")
    force_include_cols = force_include_cols or []

    # Identify numeric and boolean columns
    numeric_df = df.select_dtypes(include=["number"])
    bool_df = df.select_dtypes(include=["boolean"]).astype("Int64")

    if numeric_df.empty and bool_df.empty:
        LOGGER.warning("no numeric columns found, so no collinear features to drop")
        return df

    # Impute numeric features with mean because VIF function can't handle nulls
    imputer: sklearn.impute.SimpleImputer = sklearn.impute.SimpleImputer(
        missing_values=np.nan, strategy="mean"
    ).set_output(transform="pandas")  # type: ignore
    df_num_imputed = imputer.fit_transform(numeric_df)
    assert isinstance(df_num_imputed, pd.DataFrame)

    df_features = df_num_imputed.copy()

    n_features_dropped_so_far = 0

    if not bool_df.empty:
        bool_imputer: sklearn.impute.SimpleImputer = sklearn.impute.SimpleImputer(
            missing_values=np.nan, strategy="most_frequent"
        ).set_output(transform="pandas")  # type: ignore

        df_bool_imputed = bool_imputer.fit_transform(bool_df)

        assert isinstance(df_bool_imputed, pd.DataFrame)

        df_features = pd.concat([df_features, df_bool_imputed], axis=1)

    # calculate initial VIFs for features that aren't force-included
    uncentered_vif_dict = {
        col: variance_inflation_factor(df_features, col_idx)
        for col_idx, col in enumerate(df_features.columns)
        if col not in force_include_cols
    }
    if np.isinf(list(uncentered_vif_dict.values())).all():
        LOGGER.warning(
            "all features are perfectly correlated with one another; "
            "no collinear features will be dropped ..."
        )
        return df

    while (max_vif := max(uncentered_vif_dict.values())) >= threshold:
        highest_vif_cols = [
            col for col, vif in uncentered_vif_dict.items() if vif >= max_vif
        ]
        n_features_dropped_so_far += len(highest_vif_cols)
        LOGGER.info(
            "dropping %s columns with VIF >= %s: %s ...",
            len(highest_vif_cols),
            threshold,
            highest_vif_cols,
        )
        df = df.drop(columns=highest_vif_cols)
        df_features = df_features.drop(columns=highest_vif_cols)

        # recalculate VIFs after dropping columns
        uncentered_vif_dict = {
            col: variance_inflation_factor(df_features, col_idx)
            for col_idx, col in enumerate(df_features.columns)
            if col not in force_include_cols
        }

    LOGGER.info("dropping %s collinear features", n_features_dropped_so_far)

    return df
