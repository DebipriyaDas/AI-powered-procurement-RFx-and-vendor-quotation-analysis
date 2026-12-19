import unittest
import pandas as pd
from src.catalog import catalog_df
from src.normalize import (
    parse_unit_factor,
    evaluate_technical_spec,
    normalize_quotes,
    build_price_comparison_matrix,
    build_missing_sku_matrix,
    build_commercial_comparison_table,
    calculate_basket_totals,
    generate_cost_and_risk_summary
)


class TestNormalizationEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog_df()

    def test_per_box_normalization(self):
        factor, std_unit, status = parse_unit_factor("per box")
        self.assertEqual(factor, 1.0)
        self.assertEqual(status, "Normalized")

        factor, std_unit, status = parse_unit_factor("each")
        self.assertEqual(factor, 1.0)

        factor, std_unit, status = parse_unit_factor("pcs")
        self.assertEqual(factor, 1.0)

    def test_per_100_boxes_normalization(self):
        factor, std_unit, status = parse_unit_factor("per 100 boxes")
        self.assertEqual(factor, 100.0)
        self.assertEqual(status, "Normalized")

        factor, std_unit, status = parse_unit_factor("100 pcs")
        self.assertEqual(factor, 100.0)

        factor, std_unit, status = parse_unit_factor("/100")
        self.assertEqual(factor, 100.0)

    def test_per_1000_boxes_normalization(self):
        factor, std_unit, status = parse_unit_factor("per 1000 boxes")
        self.assertEqual(factor, 1000.0)
        self.assertEqual(status, "Normalized")

        factor, std_unit, status = parse_unit_factor("per 1,000 boxes")
        self.assertEqual(factor, 1000.0)

        factor, std_unit, status = parse_unit_factor("1000 pcs")
        self.assertEqual(factor, 1000.0)

        factor, std_unit, status = parse_unit_factor("thousand")
        self.assertEqual(factor, 1000.0)

    def test_no_confusion_between_100_and_1000(self):
        f100, _, _ = parse_unit_factor("per 100 boxes")
        f1000, _, _ = parse_unit_factor("per 1000 boxes")
        self.assertEqual(f100, 100.0)
        self.assertEqual(f1000, 1000.0)
        self.assertNotEqual(f100, f1000)

    def test_price_normalization_math(self):
        extractions = [
            {
                "vendor": "Test Vendor",
                "currency": "INR",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": 48.0, "quoted_unit": "per box", "quoted_currency": "INR", "quoted_quantity": 5000},
                    {"item_id": "PKG-002", "quoted_price": 4800.0, "quoted_unit": "per 100 boxes", "quoted_currency": "INR", "quoted_quantity": 5000},
                    {"item_id": "PKG-003", "quoted_price": 48000.0, "quoted_unit": "per 1000 boxes", "quoted_currency": "INR", "quoted_quantity": 5000},
                    {"item_id": "PKG-004", "quoted_price": "INR 4,303", "quoted_unit": "per 100 boxes", "quoted_currency": "INR", "quoted_quantity": 5000},
                    {"item_id": "PKG-005", "quoted_price": "4,303.50", "quoted_unit": "per 100 boxes", "quoted_currency": "INR", "quoted_quantity": 5000},
                ]
            }
        ]
        df = normalize_quotes(extractions, self.catalog)
        self.assertEqual(len(df), 5)
        self.assertAlmostEqual(df.loc[df["item_id"] == "PKG-001", "normalized_price_native"].iloc[0], 48.0)
        self.assertAlmostEqual(df.loc[df["item_id"] == "PKG-002", "normalized_price_native"].iloc[0], 48.0)
        self.assertAlmostEqual(df.loc[df["item_id"] == "PKG-003", "normalized_price_native"].iloc[0], 48.0)
        self.assertAlmostEqual(df.loc[df["item_id"] == "PKG-004", "normalized_price_native"].iloc[0], 43.03)
        self.assertAlmostEqual(df.loc[df["item_id"] == "PKG-005", "normalized_price_native"].iloc[0], 43.035)

    def test_different_currencies_isolation_without_fx(self):
        extractions = [
            {
                "vendor": "US Vendor",
                "currency": "USD",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": 0.50, "quoted_unit": "per box", "quoted_currency": "USD", "quoted_quantity": 5000}
                ]
            },
            {
                "vendor": "IN Vendor",
                "currency": "INR",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": 40.0, "quoted_unit": "per box", "quoted_currency": "INR", "quoted_quantity": 5000}
                ]
            }
        ]
        df = normalize_quotes(extractions, self.catalog, fx_rates=None)
        us_row = df[df["vendor"] == "US Vendor"].iloc[0]
        in_row = df[df["vendor"] == "IN Vendor"].iloc[0]

        self.assertEqual(us_row["currency"], "USD")
        self.assertEqual(us_row["normalized_price_native"], 0.50)
        self.assertTrue(pd.isna(us_row["normalized_price_inr"]))
        self.assertFalse(us_row["fx_converted"])

        self.assertEqual(in_row["currency"], "INR")
        self.assertEqual(in_row["normalized_price_inr"], 40.0)

    def test_verified_fx_conversion(self):
        extractions = [
            {
                "vendor": "US Vendor",
                "currency": "USD",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": 0.50, "quoted_unit": "per box", "quoted_currency": "USD", "quoted_quantity": 5000}
                ]
            }
        ]
        fx_rates = {"USD": {"rate": 86.50, "date": "2026-12-19", "source": "RBI Reference Rate"}}
        df = normalize_quotes(extractions, self.catalog, fx_rates=fx_rates)
        us_row = df[df["vendor"] == "US Vendor"].iloc[0]

        self.assertTrue(us_row["fx_converted"])
        self.assertAlmostEqual(us_row["normalized_price_inr"], 43.25)
        self.assertIn("RBI Reference Rate", us_row["fx_details"])

    def test_null_and_zero_prices(self):
        extractions = [
            {
                "vendor": "Vendor With Gaps",
                "currency": "INR",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": None, "quoted_unit": "per box", "quoted_currency": "INR"},
                    {"item_id": "PKG-002", "quoted_price": 0.0, "quoted_unit": "per box", "quoted_currency": "INR"},
                    {"item_id": "PKG-003", "quoted_price": -5.0, "quoted_unit": "per box", "quoted_currency": "INR"},
                ]
            }
        ]
        df = normalize_quotes(extractions, self.catalog)
        for _, row in df.iterrows():
            self.assertTrue(pd.isna(row["normalized_price_native"]))
            self.assertEqual(row["normalization_status"], "Unpriced")

    def test_missing_skus_matrix(self):
        extractions = [
            {
                "vendor": "Vendor Epsilon",
                "currency": "INR",
                "items": [
                    {"item_id": f"PKG-{i:03d}", "quoted_price": 30.0, "quoted_unit": "per box", "quoted_currency": "INR"}
                    for i in range(1, 28)
                ]
            }
        ]
        df = normalize_quotes(extractions, self.catalog)
        missing_grid = build_missing_sku_matrix(df, self.catalog)

        # Check that PKG-001 is quoted and PKG-030 is missing
        pkg1_row = missing_grid[missing_grid["Item ID"] == "PKG-001"].iloc[0]
        pkg30_row = missing_grid[missing_grid["Item ID"] == "PKG-030"].iloc[0]

        self.assertIn("Quoted", pkg1_row["Vendor Epsilon"])
        self.assertIn("Missing", pkg30_row["Vendor Epsilon"])

    def test_conditional_discount_handling(self):
        extractions = [
            {
                "vendor": "Vendor Beta",
                "currency": "INR",
                "discounts": "5% volume discount applies for total order value > INR 100,000",
                "freight": "Freight paid for orders above INR 50,000",
                "items": [
                    {"item_id": "PKG-001", "quoted_price": 26.50, "quoted_unit": "per box", "quoted_currency": "INR"}
                ]
            }
        ]
        df = normalize_quotes(extractions, self.catalog)
        beta_item = df.iloc[0]

        # Price must NOT be silently discounted to 25.175
        self.assertEqual(beta_item["quoted_price"], 26.50)
        self.assertEqual(beta_item["normalized_price_native"], 26.50)
        self.assertIn("5% volume discount", beta_item["discounts"])

    def test_technical_compliance_spec(self):
        rfx_row = {"item_id": "PKG-001", "ply": "5-ply", "gsm": 180, "dimensions": "12x10x8 in"}
        
        # Exact match
        status, notes = evaluate_technical_spec("5-ply, 180 GSM, 12x10x8 in", "Corrugated carton 1", rfx_row)
        self.assertEqual(status, "Meets requirement")

        # Ply deviation
        status, notes = evaluate_technical_spec("3-ply, 180 GSM", "Corrugated carton 1", rfx_row)
        self.assertEqual(status, "Deviates from requirement")
        self.assertIn("3-ply", notes)

        # GSM deviation
        status, notes = evaluate_technical_spec("5-ply, 150 GSM", "Corrugated carton 1", rfx_row)
        self.assertEqual(status, "Deviates from requirement")
        self.assertIn("150 GSM", notes)


if __name__ == "__main__":
    unittest.main()
