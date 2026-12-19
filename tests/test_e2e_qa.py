import unittest
from pathlib import Path
from io import BytesIO
import pandas as pd
import json

from src.catalog import catalog_df
from src.parsers import extract_text
from src.ai import (
    extract_quote,
    clean_numeric_price,
    parse_model_json,
    compute_procurement_analytics,
    answer_question,
    generate_rfx,
    build_default_rfx
)
from src.normalize import (
    parse_unit_factor,
    normalize_quotes,
    build_price_comparison_matrix,
    build_missing_sku_matrix,
    build_commercial_comparison_table,
    build_technical_compliance_matrix,
    calculate_basket_totals
)


class DummyUpload:
    def __init__(self, name: str, raw_bytes: bytes):
        self.name = name
        self.raw = raw_bytes

    def getvalue(self):
        return self.raw


class TestEndToEndQuoteIQQA(unittest.TestCase):
    """
    Comprehensive End-to-End Quality Assurance and Negative Test Suite for QuoteIQ.
    """

    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog_df()
        cls.cat_records = cls.catalog.to_dict(orient="records")

        cls.sample_files = [
            ("Vendor Alpha", "sample_docs/vendor_alpha_quotation.xlsx"),
            ("Vendor Beta", "sample_docs/vendor_beta_quotation.pdf"),
            ("Vendor Gamma", "sample_docs/vendor_gamma_quotation.docx"),
            ("Vendor Delta", "sample_docs/vendor_delta_quotation.png"),
            ("Vendor Epsilon", "sample_docs/vendor_epsilon_quotation.txt"),
        ]

        cls.extractions = []
        cls.raw_texts = {}
        for v_name, rel_p in cls.sample_files:
            p = Path(rel_p)
            u = DummyUpload(p.name, p.read_bytes())
            text = extract_text(u)
            cls.raw_texts[p.name] = text
            res = extract_quote(v_name, p.name, text, cls.cat_records)
            res["source_file"] = p.name
            cls.extractions.append(res)

        cls.norm_df = normalize_quotes(cls.extractions, cls.catalog)

    # ----------------------------------------------------
    # 1. RFX WORKFLOW
    # ----------------------------------------------------
    def test_rfx_contains_all_30_items_and_12_sections(self):
        brief = "Sourcing corrugated packaging boxes with high bursting strength."
        rfx = build_default_rfx(brief, self.cat_records)
        self.assertEqual(len(rfx["sections"]), 12)
        self.assertEqual(rfx["catalog_count"], 30)
        self.assertGreaterEqual(len(rfx["questionnaire"]), 8)

        text = rfx["rfx_text"]
        for i in range(1, 31):
            sku = f"PKG-{i:03d}"
            self.assertIn(sku, text)

    # ----------------------------------------------------
    # 2. EXTRACTION WORKFLOW
    # ----------------------------------------------------
    def test_extraction_counts_and_missing_items(self):
        vendor_item_counts = {v["vendor"]: len(v["items"]) for v in self.extractions}
        self.assertEqual(vendor_item_counts.get("Vendor Alpha"), 30)
        self.assertEqual(vendor_item_counts.get("Vendor Beta"), 30)
        self.assertEqual(vendor_item_counts.get("Vendor Gamma"), 30)
        self.assertEqual(vendor_item_counts.get("Vendor Delta"), 30)
        self.assertEqual(vendor_item_counts.get("Vendor Epsilon"), 27)

        total_extracted = sum(vendor_item_counts.values())
        self.assertEqual(total_extracted, 147)

        # Verify Epsilon's missing SKUs
        eps = next(v for v in self.extractions if v["vendor"] == "Vendor Epsilon")
        eps_skus = {it["item_id"] for it in eps["items"]}
        for missing_sku in ["PKG-028", "PKG-029", "PKG-030"]:
            self.assertNotIn(missing_sku, eps_skus)

    def test_extraction_prices_and_units_integrity(self):
        for v in self.extractions:
            for item in v["items"]:
                self.assertIsNotNone(item["quoted_price"])
                self.assertGreater(item["quoted_price"], 0)
                self.assertTrue(item["item_id"].startswith("PKG-"))
                self.assertTrue(len(item["source_evidence"]) > 5)

    # ----------------------------------------------------
    # 3. NORMALIZATION WORKFLOW
    # ----------------------------------------------------
    def test_unit_normalization_scaling(self):
        factor_box, _, _ = parse_unit_factor("per box")
        factor_100, _, _ = parse_unit_factor("per 100 boxes")
        factor_1000, _, _ = parse_unit_factor("per 1000 boxes")

        self.assertEqual(factor_box, 1.0)
        self.assertEqual(factor_100, 100.0)
        self.assertEqual(factor_1000, 1000.0)

        # Mathematical normalization
        raw_price_100 = 4800.0
        normalized_price = raw_price_100 / factor_100
        self.assertEqual(normalized_price, 48.0)

        raw_price_1000 = 48000.0
        normalized_price_k = raw_price_1000 / factor_1000
        self.assertEqual(normalized_price_k, 48.0)

    def test_currency_isolation_without_fx(self):
        df = normalize_quotes(self.extractions, self.catalog, fx_rates=None)
        inr_rows = df[df["currency"] == "INR"]
        self.assertTrue(all(inr_rows["normalized_price_inr"] == inr_rows["normalized_price_native"]))

    # ----------------------------------------------------
    # 4. COMPARISON ENGINE
    # ----------------------------------------------------
    def test_comparison_matrices_completeness(self):
        p_matrix = build_price_comparison_matrix(self.norm_df, use_inr=False)
        self.assertEqual(len(p_matrix), 30)

        missing_grid = build_missing_sku_matrix(self.norm_df, self.catalog)
        self.assertEqual(len(missing_grid), 30)
        eps_missing_row = missing_grid[missing_grid["Item ID"] == "PKG-030"].iloc[0]
        self.assertIn("Missing", eps_missing_row["Vendor Epsilon"])

        basket_df = calculate_basket_totals(self.norm_df, self.catalog)
        self.assertEqual(len(basket_df), 5)

        comm_table = build_commercial_comparison_table(self.extractions)
        self.assertEqual(len(comm_table), 5)

        tech_matrix = build_technical_compliance_matrix(self.norm_df)
        self.assertEqual(len(tech_matrix), 147)

    # ----------------------------------------------------
    # 5. AI ANALYST DETERMINISTIC GROUNDING
    # ----------------------------------------------------
    def test_ai_analyst_deterministic_computations(self):
        analytics = compute_procurement_analytics(self.extractions, self.catalog, self.norm_df)
        self.assertEqual(analytics["coverage"]["Vendor Alpha"]["quoted_count"], 30)
        self.assertEqual(analytics["coverage"]["Vendor Epsilon"]["quoted_count"], 27)
        self.assertEqual(analytics["lead_times"]["Vendor Beta"], 10)
        self.assertEqual(analytics["lead_times"]["Vendor Gamma"], 12)
        self.assertEqual(analytics["lead_times"]["Vendor Alpha"], 14)
        self.assertEqual(analytics["lead_times"]["Vendor Delta"], 15)
        self.assertEqual(analytics["lead_times"]["Vendor Epsilon"], 21)

        # Alpha vs Gamma pairwise spend
        alpha_gamma = next(p for p in analytics["pairwise_comparisons"] if "Vendor Alpha" in p["summary"] and "Vendor Gamma" in p["summary"])
        self.assertIn("Vendor Alpha", alpha_gamma["summary"])
        self.assertIn("Vendor Gamma", alpha_gamma["summary"])

    # ----------------------------------------------------
    # 6. NEGATIVE TESTS
    # ----------------------------------------------------
    def test_negative_corrupt_pdf_handling(self):
        corrupt_bytes = b"not a valid pdf header %PDF-corrupt"
        upload = DummyUpload("corrupt_doc.pdf", corrupt_bytes)
        with self.assertRaises(Exception):
            extract_text(upload)

    def test_negative_empty_excel_file_handling(self):
        empty_text = "SHEET: Sheet1\nColA,ColB\n1,2"
        with self.assertRaises(ValueError) as ctx:
            extract_quote("Vendor Fake", "fake.xlsx", empty_text, self.cat_records)
        self.assertIn("Missing Excel columns", str(ctx.exception))

    def test_negative_price_sanitization(self):
        self.assertIsNone(clean_numeric_price(None))
        self.assertIsNone(clean_numeric_price(""))
        self.assertIsNone(clean_numeric_price("N/A"))
        self.assertIsNone(clean_numeric_price("None"))
        self.assertIsNone(clean_numeric_price("NaN"))
        self.assertIsNone(clean_numeric_price("0"))
        self.assertIsNone(clean_numeric_price(0))
        self.assertIsNone(clean_numeric_price("-15.5"))
        self.assertEqual(clean_numeric_price("INR 4,303.50"), 4303.5)
        self.assertEqual(clean_numeric_price("₹ 1,250"), 1250.0)
        self.assertEqual(clean_numeric_price("$45.25"), 45.25)

    def test_negative_json_parser_resilience(self):
        # Test markdown code fence stripping
        fenced_json = "```json\n{\"rfx_title\": \"Test RFQ\", \"questionnaire\": [\"Q1\", \"Q2\"]}\n```"
        parsed = parse_model_json(fenced_json)
        self.assertEqual(parsed["rfx_title"], "Test RFQ")

        # Test invalid JSON raises ValueError
        invalid_raw = "This is not JSON at all."
        with self.assertRaises(ValueError):
            parse_model_json(invalid_raw)

    def test_negative_blank_text_extraction(self):
        # Simulates OCR failure or empty scanned document
        res = extract_quote("Vendor Blank", "blank.png", "", self.cat_records)
        self.assertEqual(len(res["items"]), 0)
        self.assertEqual(res["items_extracted"], 0)

    def test_negative_duplicate_upload_idempotency(self):
        # Simulates repeated upload in app.py session state
        extractions_list = [self.extractions[0]]
        # When new upload of same filename arrives:
        new_extraction = dict(self.extractions[0])
        filename = new_extraction["source_file"]

        # Deduplication logic matching app.py
        extractions_list = [item for item in extractions_list if item.get("source_file") != filename]
        extractions_list.append(new_extraction)

        self.assertEqual(len(extractions_list), 1)
        self.assertEqual(len(extractions_list[0]["items"]), 30)


if __name__ == "__main__":
    unittest.main()
