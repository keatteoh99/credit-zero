import pandas as pd
import pytest

from credit_zero.data.schemas import (
    APPLICATION_SCHEMA,
    BUREAU_SCHEMA,
    FEATURE_SCHEMA,
    INSTALLMENTS_SCHEMA,
    DataValidationError,
    soft_checks,
    validate,
)
from credit_zero.features import bureau as bureau_module
from credit_zero.features import installments as installments_module
from credit_zero.features.build import build_feature_table


def applications() -> pd.DataFrame:
    """Three applicants: 1 has a bureau record and instalments, 2 has neither, 3 has no job."""
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 2, 3],
            "TARGET": [0, 1, 0],
            "AMT_CREDIT": [1000.0, 2000.0, 3000.0],
            "AMT_INCOME_TOTAL": [500.0, 500.0, 500.0],
            "AMT_ANNUITY": [100.0, None, 300.0],
            "AMT_GOODS_PRICE": [900.0, 2000.0, None],
            "REGION_RATING_CLIENT": [1, 2, 3],
            "EXT_SOURCE_1": [0.5, None, 0.1],
            "EXT_SOURCE_2": [0.5, 0.6, 0.7],
            "EXT_SOURCE_3": [None, 0.2, 0.3],
            "NAME_CONTRACT_TYPE": ["Cash loans", "Cash loans", "Revolving loans"],
            "NAME_INCOME_TYPE": ["Working", "Working", "Pensioner"],
            "NAME_EDUCATION_TYPE": ["Higher education"] * 3,
            "NAME_HOUSING_TYPE": ["With parents"] * 3,
            "NAME_FAMILY_STATUS": ["Married", "Unknown", "Widow"],
            "CODE_GENDER": ["F", "M", "XNA"],
            "CNT_FAM_MEMBERS": [2.0, 1.0, None],
            "DAYS_BIRTH": [-10000, -9000, -22000],
            "DAYS_EMPLOYED": [-100, 0, 365243],
            "FLAG_OWN_CAR": ["Y", "N", "N"],
            "FLAG_OWN_REALTY": ["Y", "N", "Y"],
        }
    )


def bureau() -> pd.DataFrame:
    """Includes a negative debt and an update after the application: both must be accepted."""
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 3],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
            "DAYS_CREDIT": [-100, -900, -50],
            "DAYS_CREDIT_UPDATE": [-10, 5, -1],
            "CREDIT_DAY_OVERDUE": [0, 0, 3],
            "AMT_CREDIT_MAX_OVERDUE": [0.0, None, 20.0],
            "AMT_CREDIT_SUM": [1000.0, 500.0, 800.0],
            "AMT_CREDIT_SUM_DEBT": [-50.0, None, 400.0],
        }
    )


def installments() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1],
            "SK_ID_PREV": [10, 10],
            "NUM_INSTALMENT_VERSION": [1.0, 1.0],
            "NUM_INSTALMENT_NUMBER": [1, 2],
            "DAYS_INSTALMENT": [-60.0, -30.0],
            "DAYS_ENTRY_PAYMENT": [-61.0, None],
            "AMT_INSTALMENT": [100.0, 100.0],
            "AMT_PAYMENT": [100.0, None],
        }
    )


def write_raw(folder, apps=None) -> None:
    (applications() if apps is None else apps).to_csv(
        folder / "application_train.csv", index=False
    )
    bureau().to_csv(folder / "bureau.csv", index=False)
    installments().to_csv(folder / "installments_payments.csv", index=False)


@pytest.fixture
def features(tmp_path) -> pd.DataFrame:
    write_raw(tmp_path)
    return build_feature_table(tmp_path, tmp_path / "features.parquet")


def error_for(df: pd.DataFrame, schema) -> str:
    with pytest.raises(DataValidationError) as error:
        validate(df, schema, "demo.csv")
    return str(error.value)


# ---------- raw files ----------


def test_good_raw_data_passes(capsys):
    validate(applications(), APPLICATION_SCHEMA, "application_train.csv")
    validate(bureau(), BUREAU_SCHEMA, "bureau.csv")
    validate(installments(), INSTALLMENTS_SCHEMA, "installments_payments.csv")

    assert "Validated application_train.csv: 3 rows" in capsys.readouterr().out


def test_schemas_cover_exactly_the_columns_we_load():
    assert set(BUREAU_SCHEMA.columns) == set(bureau_module.COLUMNS)
    assert set(INSTALLMENTS_SCHEMA.columns) == set(installments_module.DTYPES)


@pytest.mark.parametrize(
    ("column", "values", "expected"),
    [
        ("SK_ID_CURR", [1, 1, 3], "SK_ID_CURR: must be unique (2 rows, e.g. 1)"),
        ("TARGET", [0, 1, 2], "TARGET: must be 0 or 1 (1 rows, e.g. 2)"),
        ("TARGET", [0, 1, None], "TARGET: must not be missing (1 rows)"),
        ("AMT_CREDIT", ["a", "b", "c"], "AMT_CREDIT: must be a number"),
        ("AMT_CREDIT", [0.0, 1.0, 1.0], "AMT_CREDIT: must be above 0 (1 rows, e.g. 0.0)"),
        ("AMT_CREDIT", [float("inf"), 1.0, 1.0], "AMT_CREDIT: must be finite"),
        ("DAYS_EMPLOYED", [-1, 5, 365243], "DAYS_EMPLOYED: must be 0 or less, or 365243"),
        ("DAYS_BIRTH", [-9000, -9000, -1000], "DAYS_BIRTH: must give an age from 18 to 100"),
        ("NAME_INCOME_TYPE", ["Working", "Pilot", "Working"], "(1 rows, e.g. Pilot)"),
    ],
)
def test_bad_application_values_are_named(column, values, expected):
    message = error_for(applications().assign(**{column: values}), APPLICATION_SCHEMA)

    assert message.startswith("Validation failed for demo.csv:")
    assert expected in message
    assert len(message.splitlines()) == 2  # only the real problem is listed


def test_every_problem_is_listed_at_once():
    bad = applications().drop(columns="AMT_INCOME_TOTAL").assign(TARGET=[0, 1, 2])

    message = error_for(bad, APPLICATION_SCHEMA)

    assert "AMT_INCOME_TOTAL: column is missing" in message
    assert "TARGET: must be 0 or 1" in message


# ---------- feature table ----------


def test_built_feature_table_passes(features):
    validate(features, FEATURE_SCHEMA, "feature table")

    assert features["is_thin_file"].tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("column", "values", "expected"),
    [
        ("credit_to_income", [-1.0, 1.0, 1.0], "credit_to_income: must be 0 or more"),
        ("inst_late_share", [1.5, None, None], "inst_late_share: must be between 0 and 1"),
        ("SK_ID_CURR", [1, 1, 3], "SK_ID_CURR: must be unique"),
        ("is_thin_file", [True, True, False], "is_thin_file must be True exactly when"),
        ("bureau_loan_count", [1.0, 1.0, 1.0], "bureau_* columns must be missing when"),
        ("surprise", [1, 2, 3], "surprise: unexpected column"),
    ],
)
def test_bad_feature_values_are_named(features, column, values, expected):
    assert expected in error_for(features.assign(**{column: values}), FEATURE_SCHEMA)


# ---------- the build ----------


@pytest.mark.parametrize(
    ("bad_apps", "expected"),
    [
        (applications().assign(TARGET=[0, 1, 2]), "TARGET: must be 0 or 1"),
        (applications().drop(columns="AMT_CREDIT"), "AMT_CREDIT: column is missing"),
    ],
)
def test_failed_build_keeps_the_last_good_table(tmp_path, bad_apps, expected):
    output = tmp_path / "features.parquet"
    write_raw(tmp_path)
    build_feature_table(tmp_path, output)
    before = output.read_bytes()

    write_raw(tmp_path, bad_apps)
    with pytest.raises(DataValidationError, match=expected):
        build_feature_table(tmp_path, output)

    assert output.read_bytes() == before


def test_text_in_a_typed_column_names_the_file_and_column(tmp_path):
    write_raw(tmp_path)
    installments().assign(AMT_PAYMENT=["100", "abc"]).to_csv(
        tmp_path / "installments_payments.csv", index=False
    )

    with pytest.raises(DataValidationError) as error:
        build_feature_table(tmp_path, tmp_path / "features.parquet")

    assert "installments_payments.csv" in str(error.value)
    assert "AMT_PAYMENT" in str(error.value)


# ---------- soft checks ----------


def table(rows: int, defaults: int, thin: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "TARGET": [1] * defaults + [0] * (rows - defaults),
            "is_thin_file": [True] * thin + [False] * (rows - thin),
        }
    )


def test_soft_checks_are_quiet_for_expected_data():
    assert soft_checks(table(100, defaults=8, thin=14)) == []
    assert soft_checks(table(100, defaults=8, thin=14), previous_rows=95) == []


def test_soft_checks_warn_about_each_difference():
    warnings = soft_checks(table(100, defaults=20, thin=50), previous_rows=200)

    assert warnings == [
        "default rate is 20.0%, expected 6% to 10%",
        "thin-file share is 50.0%, expected 10% to 20%",
        "row count changed by -50.0% since the last build (200 to 100)",
    ]


def test_warnings_are_printed_but_do_not_stop_the_build(tmp_path, capsys):
    write_raw(tmp_path)
    output = tmp_path / "features.parquet"
    output.write_bytes(b"damaged file")  # must not stop the build either

    build_feature_table(tmp_path, output)

    assert "WARNING: default rate is 33.3%" in capsys.readouterr().out
    assert len(pd.read_parquet(output)) == 3
