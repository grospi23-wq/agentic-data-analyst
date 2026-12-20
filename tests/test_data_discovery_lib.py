"""
test_data_discovery_lib.py
--------------------------
Comprehensive tests for lib/data_discovery_lib.py.

Coverage targets:
  - _classify_column     — families, hints, eligibility and structural facts
  - _detect_by_name      — shared-name relationship detection, joinability filter
  - _verify_by_value_overlap — coverage, cardinality, join hint
  - run_dataset_discovery — CSV + Excel integration, column metadata correctness
  - get_semantic_sample  — empty DF, float rounding, row limits
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from data_discovery_lib import (
    _classify_column,
    _detect_by_name,
    _verify_by_value_overlap,
    run_dataset_discovery,
    get_semantic_sample,
    GlobalDiscoveryMap,
    SheetMetadata,
    ColumnRelationship,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_csv_file(tmp_path):
    f = tmp_path / "sales.csv"
    df = pd.DataFrame({
        "A": [1, 2, 3],
        "B": ["x", "y", "z"],
        "C": pd.date_range("2023-01-01", periods=3),
    })
    df.to_csv(f, index=False)
    return str(f)


@pytest.fixture
def sample_excel_file(tmp_path):
    f = tmp_path / "workbook.xlsx"
    df1 = pd.DataFrame({"A": [1, 2], "B": ["x", "y"]})
    df2 = pd.DataFrame({"C": [3, 4], "D": ["z", "w"]})
    with pd.ExcelWriter(f, engine="openpyxl") as writer:
        df1.to_excel(writer, sheet_name="Sheet1", index=False)
        df2.to_excel(writer, sheet_name="Sheet2", index=False)
    return str(f)


@pytest.fixture
def joinable_excel_file(tmp_path):
    """Excel with two sheets sharing a customer_id column (detectable relationship)."""
    f = tmp_path / "joinable.xlsx"
    customers = pd.DataFrame({
        "customer_id": range(1, 51),
        "name": [f"Customer {i}" for i in range(1, 51)],
        "region": ["North", "South"] * 25,
    })
    orders = pd.DataFrame({
        "order_id": range(100, 200),
        "customer_id": [i % 50 + 1 for i in range(100)],
        "amount": np.random.default_rng(42).uniform(10, 500, 100).round(2),
    })
    with pd.ExcelWriter(f, engine="openpyxl") as writer:
        customers.to_excel(writer, sheet_name="customers", index=False)
        orders.to_excel(writer, sheet_name="orders", index=False)
    return str(f)


# ---------------------------------------------------------------------------
# _classify_column
# ---------------------------------------------------------------------------

class TestClassifyColumn:
    def test_datetime_series(self):
        s = pd.Series(pd.date_range("2023-01-01", periods=10), name="created_at")
        assert _classify_column(s).value_family == "temporal"

    @pytest.mark.parametrize("name,role", [
        ("order_id", "identifier_candidate"), ("customer_key", "identifier_candidate"),
        ("product_code", "code_candidate"), ("item_num", "undetermined"), ("ref_no", "undetermined"),
    ])
    def test_name_hints_do_not_override_numeric_type(self, name, role):
        meta = _classify_column(pd.Series(range(100), name=name))
        assert meta.inferred_role == role and meta.name_hint == name.split("_")[-1]
        assert meta.value_family == "numeric" and meta.numeric_measurement

    @pytest.mark.parametrize("values", [range(200), [1, 2, 3] * 20])
    def test_id_hint_is_independent_of_distinct_count(self, values):
        meta = _classify_column(pd.Series(values, name="store_id"))
        assert meta.inferred_role == "identifier_candidate"
        assert meta.distinct_count == len(set(values))

    @pytest.mark.parametrize("values,expected_distinct,expected_eligible", [
        ([5, 5, 5, 5, 5], 1, False),          # constant
        ([10, 10, 10, 100], 2, True),         # legitimate 2-distinct Tukey outlier (n >= 4)
        ([1, 2, 3], 3, False),                # n < 4 (Tukey IQR cannot flag outliers)
        ([1, 2, 3, 100], 4, True),            # n >= 4 and non-constant
        (list(range(3)) * 5, 3, True),        # low-distinct non-constant measure (no arbitrary 20 cutoff)
        (list(range(19)) * 2, 19, True),      # 19 distinct values
        (list(range(40)), 40, True),          # 40 distinct values
    ])
    def test_outlier_eligibility_is_principled_and_separate_from_role(self, values, expected_distinct, expected_eligible):
        meta = _classify_column(pd.Series(values, name="quantity"))
        assert meta.inferred_role == "measure_candidate"
        assert meta.distinct_count == expected_distinct and meta.outlier_eligible == expected_eligible

    @pytest.mark.parametrize("distinct", [4, 50, 200])
    def test_distinct_text_does_not_imply_free_text(self, distinct):
        meta = _classify_column(pd.Series([f"City_{i}" for i in range(distinct)] * 2, name="city"))
        assert meta.value_family == "text" and meta.inferred_role == "undetermined"
        assert meta.distinct_count == distinct and not meta.numeric_measurement

    def test_empty_series_has_no_observed_numeric_support(self):
        meta = _classify_column(pd.Series([], dtype="float64", name="empty"))
        assert meta.value_family == "empty" and meta.profile == "none"


def _make_sheet(name: str, *columns: str) -> SheetMetadata:
    """Exercise the candidate filter with actual discovery metadata."""
    values = {"region": ["a", "b"] * 50, "notes": [f"note{i}" for i in range(100)]}
    return SheetMetadata(name=name, columns=[
        _classify_column(pd.Series(values.get(col, range(100)), name=col)) for col in columns
    ], row_count=100, inspected_rows=100)


class TestDetectByName:
    def test_shared_id_column_detected(self):
        sheets = {
            "orders": _make_sheet("orders", "customer_id", "amount"),
            "customers": _make_sheet("customers", "customer_id", "name"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 1
        assert rels[0].column_a == "customer_id" or rels[0].column_b == "customer_id"

    def test_id_suffix_is_identifier_evidence(self):
        sheets = {
            "a": _make_sheet("a", "order_id"),
            "b": _make_sheet("b", "order_id"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 1
        assert rels[0].name_basis == "identifier"

    def test_shared_name_without_id_hint(self):
        sheets = {
            "a": _make_sheet("a", "region"),
            "b": _make_sheet("b", "region"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 1
        assert rels[0].name_basis == "shared_name"

    def test_high_distinct_amount_not_suggested(self):
        sheets = {
            "a": _make_sheet("a", "amount"),
            "b": _make_sheet("b", "amount"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 0

    def test_free_text_column_not_joinable(self):
        sheets = {
            "a": _make_sheet("a", "notes"),
            "b": _make_sheet("b", "notes"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 0

    def test_no_shared_columns_returns_empty(self):
        sheets = {
            "a": _make_sheet("a", "col_x"),
            "b": _make_sheet("b", "col_y"),
        }
        assert _detect_by_name(sheets) == []

    def test_single_sheet_returns_empty(self):
        sheets = {"only": _make_sheet("only", "id")}
        assert _detect_by_name(sheets) == []

    def test_case_insensitive_matching(self):
        """Column names are matched case-insensitively."""
        sheets = {
            "a": _make_sheet("a", "CustomerID"),
            "b": _make_sheet("b", "customerid"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 1

    def test_three_sheets_all_pairs_checked(self):
        """With 3 sheets sharing the same column, 3 relationships are detected."""
        sheets = {
            "a": _make_sheet("a", "item_id"),
            "b": _make_sheet("b", "item_id"),
            "c": _make_sheet("c", "item_id"),
        }
        rels = _detect_by_name(sheets)
        assert len(rels) == 3  # pairs: (a,b), (a,c), (b,c)


# ---------------------------------------------------------------------------
# _verify_by_value_overlap
# ---------------------------------------------------------------------------

class TestVerifyByValueOverlap:
    def _base_rel(self, sheet_a="orders", col_a="customer_id",
                  sheet_b="customers", col_b="customer_id") -> ColumnRelationship:
        return ColumnRelationship(
            sheet_a=sheet_a, column_a=col_a,
            sheet_b=sheet_b, column_b=col_b,
            detection_method="name_match",
        )

    def test_high_overlap_relationship_preserved(self):
        """Two columns with strong value overlap survive verification."""
        ids = list(range(1, 51))
        dfs = {
            "customers": pd.DataFrame({"customer_id": ids}),
            "orders": pd.DataFrame({"customer_id": ids * 3}),  # all values in customers
        }
        rel = self._base_rel()
        result = _verify_by_value_overlap(dfs, [rel])
        assert len(result) == 1
        assert result[0].detection_method == "combined"

    def test_disjoint_relationship_filtered(self):
        """No shared key means no observed relationship."""
        dfs = {
            "a": pd.DataFrame({"customer_id": range(1, 101)}),
            "b": pd.DataFrame({"customer_id": range(5000, 5100)}),  # no overlap
        }
        rel = self._base_rel(sheet_a="a", sheet_b="b")
        result = _verify_by_value_overlap(dfs, [rel])
        assert len(result) == 0

    def test_one_to_many_cardinality_detected(self):
        """Unique in A, non-unique in B → one_to_many.

        sheet_a must be the unique (parent) side; sheet_b the repeating (child) side.
        """
        dfs = {
            "customers": pd.DataFrame({"customer_id": range(1, 51)}),           # unique
            "orders": pd.DataFrame({"customer_id": [i % 50 + 1 for i in range(200)]}),  # non-unique
        }
        # Place customers (unique) as sheet_a so is_unique_a=True
        rel = ColumnRelationship(
            sheet_a="customers", column_a="customer_id",
            sheet_b="orders", column_b="customer_id",
            detection_method="name_match",
        )
        result = _verify_by_value_overlap(dfs, [rel])
        rel, = result
        assert rel.cardinality == "one_to_many" and rel.left_sheet_hint == "orders"

    def test_many_to_many_cardinality_detected(self):
        """Neither column unique → many_to_many."""
        shared = [1, 2, 3, 1, 2, 3] * 10
        dfs = {
            "a": pd.DataFrame({"customer_id": shared}),
            "b": pd.DataFrame({"customer_id": shared}),
        }
        rel = self._base_rel(sheet_a="a", sheet_b="b")
        result = _verify_by_value_overlap(dfs, [rel])
        rel, = result
        assert rel.cardinality == "many_to_many" and rel.join_type_hint == "unknown"

    def test_missing_sheet_cannot_supply_evidence(self):
        assert _verify_by_value_overlap({}, [self._base_rel()]) == []

    def test_observed_overlap_counts(self):
        ids = list(range(1, 101))
        dfs = {
            "customers": pd.DataFrame({"customer_id": ids}),
            "orders": pd.DataFrame({"customer_id": ids * 2}),
        }
        rel, = _verify_by_value_overlap(dfs, [self._base_rel()])
        assert (rel.shared_keys, rel.matched_pairs) == (100, 200)
        assert (rel.side_a.matched_rows, rel.side_b.matched_rows) == (200, 100)
        assert "confidence" not in rel.model_dump()

    def test_identifier_hints_prioritized_over_low_distinctness(self):
        sheets = {name: _make_sheet(name, "region", "user_id") for name in ("b", "a")}
        assert [r.column_a for r in _detect_by_name(sheets)] == ["user_id", "region"]


# ---------------------------------------------------------------------------
# run_dataset_discovery — integration
# ---------------------------------------------------------------------------

class TestRunDatasetDiscovery:
    def test_csv_returns_global_discovery_map(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        assert isinstance(result, GlobalDiscoveryMap)
        assert result.source_type == "csv"
        assert len(result.sheets) == 1
        assert result.total_rows == 3

    def test_csv_sheet_keyed_by_filename_stem(self, tmp_path):
        f = tmp_path / "my_dataset.csv"
        pd.DataFrame({"x": [1, 2]}).to_csv(f, index=False)
        result = run_dataset_discovery(str(f))
        assert "my_dataset" in result.sheets

    def test_csv_column_count(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        sheet = list(result.sheets.values())[0]
        assert len(sheet.columns) == 3

    def test_csv_column_metadata_populated(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        sheet = list(result.sheets.values())[0]
        col_names = {c.name for c in sheet.columns}
        assert "A" in col_names
        assert "B" in col_names

    def test_csv_column_has_sample_values(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        sheet = list(result.sheets.values())[0]
        for col in sheet.columns:
            assert isinstance(col.sample_values, list)

    def test_csv_sample_rows_is_string(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        sheet = list(result.sheets.values())[0]
        assert isinstance(sheet.sample_rows, str)
        assert len(sheet.sample_rows) > 0

    def test_excel_returns_correct_sheet_count(self, sample_excel_file):
        result = run_dataset_discovery(sample_excel_file)
        assert result.source_type == "excel"
        assert len(result.sheets) == 2
        assert "Sheet1" in result.sheets
        assert "Sheet2" in result.sheets

    def test_excel_total_rows_summed(self, sample_excel_file):
        result = run_dataset_discovery(sample_excel_file)
        assert result.total_rows == 4

    def test_excel_per_sheet_row_count(self, sample_excel_file):
        result = run_dataset_discovery(sample_excel_file)
        assert result.sheets["Sheet1"].row_count == 2
        assert result.sheets["Sheet2"].row_count == 2

    def test_excel_relationships_detected_for_joinable_sheets(self, joinable_excel_file):
        result = run_dataset_discovery(joinable_excel_file)
        # customer_id appears in both sheets — should be detected
        rel_columns = {r.column_a for r in result.relationships} | {r.column_b for r in result.relationships}
        assert "customer_id" in rel_columns

    def test_excel_suggested_joins_is_list(self, joinable_excel_file):
        result = run_dataset_discovery(joinable_excel_file)
        assert isinstance(result.suggested_joins, list)

    def test_source_path_set(self, sample_csv_file):
        result = run_dataset_discovery(sample_csv_file)
        assert sample_csv_file in result.source_path or Path(sample_csv_file).name in result.source_path

    def test_missing_file_raises_file_not_found(self):
        with pytest.raises((FileNotFoundError, Exception)):
            run_dataset_discovery("does_not_exist.xlsx")


# ---------------------------------------------------------------------------
# get_semantic_sample
# ---------------------------------------------------------------------------

class TestGetSemanticSample:
    def test_returns_markdown_table(self):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        result = get_semantic_sample(df, n_rows=3)
        assert "|" in result
        assert "a" in result
        assert "b" in result

    def test_empty_dataframe_returns_empty_message(self):
        df = pd.DataFrame()
        result = get_semantic_sample(df)
        assert "Empty" in result

    def test_n_rows_limits_output(self):
        df = pd.DataFrame({"x": range(100)})
        result = get_semantic_sample(df, n_rows=3)
        # Markdown table with 3 data rows + 2 header rows = 5 lines
        data_lines = [l for l in result.split("\n") if "|" in l and "---" not in l and "x" not in l]
        assert len(data_lines) <= 3

    def test_n_rows_larger_than_df_does_not_raise(self):
        df = pd.DataFrame({"x": [1, 2]})
        result = get_semantic_sample(df, n_rows=100)
        assert isinstance(result, str)

    def test_float_columns_rounded(self):
        """Floats are rounded to 4 decimal places to reduce token noise."""
        df = pd.DataFrame({"price": [1.23456789, 2.98765432]})
        result = get_semantic_sample(df, n_rows=2)
        # The raw 8-digit float should not appear
        assert "1.23456789" not in result
        assert "2.98765432" not in result

    def test_all_columns_present_in_header(self):
        df = pd.DataFrame({"id": [1], "name": ["Alice"], "score": [0.9]})
        result = get_semantic_sample(df, n_rows=1)
        assert "id" in result
        assert "name" in result
        assert "score" in result

    def test_invalid_input_raises(self):
        with pytest.raises(AttributeError):
            get_semantic_sample([1, 2, 3])  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# ColumnRelationship — model validation
# ---------------------------------------------------------------------------

class TestColumnRelationshipModel:
    @pytest.mark.parametrize("invalid", [{"scope": "certain"}, {"matched_pairs": -1}, {"shared_keys": -1}])
    def test_invalid_observation_rejected(self, invalid):
        with pytest.raises(ValueError):
            ColumnRelationship(sheet_a="a", column_a="id", sheet_b="b", column_b="id", **invalid)

    def test_valid_relationship_constructed(self):
        rel = ColumnRelationship(sheet_a="orders", column_a="customer_id",
                                 sheet_b="customers", column_b="customer_id")
        assert rel.scope == "unverified" and rel.shared_keys is None
        assert rel.cardinality == rel.join_type_hint == "unknown"
