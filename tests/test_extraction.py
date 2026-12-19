import unittest
from pathlib import Path
from src.catalog import catalog_df
from src.parsers import extract_text
from src.ai import extract_quote
from src.normalize import normalize_quotes


class DummyUpload:
    """Mock Streamlit uploaded file object."""
    def __init__(self, path: Path):
        self.name = path.name
        self.raw = path.read_bytes()

    def getvalue(self):
        return self.raw


class TestQuotationExtraction(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cat_df = catalog_df()
        cls.cat_records = cls.cat_df.to_dict(orient="records")

    def test_vendor_alpha_excel(self):
        file_path = Path("sample_docs/vendor_alpha_quotation.xlsx")
        self.assertTrue(file_path.exists(), f"Sample file not found: {file_path}")

        upload = DummyUpload(file_path)
        text = extract_text(upload)
        result = extract_quote("Vendor Alpha", file_path.name, text, self.cat_records)

        self.assertEqual(result["vendor"], "Vendor Alpha")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["items"]), 30)
        self.assertEqual(result["items_extracted"], 30)
        self.assertTrue(len(result["payment_terms"]) > 0)
        self.assertEqual(result["delivery_days"], 14)

        for item in result["items"]:
            self.assertTrue(item["item_id"].startswith("PKG-"))
            self.assertIsNotNone(item["quoted_price"])
            self.assertGreater(item["quoted_price"], 0)
            self.assertEqual(item["quoted_unit"], "per box")
            self.assertEqual(item["confidence"], 1.0)
            self.assertGreater(len(item["source_evidence"]), 0)

    def test_vendor_beta_pdf(self):
        file_path = Path("sample_docs/vendor_beta_quotation.pdf")
        self.assertTrue(file_path.exists(), f"Sample file not found: {file_path}")

        upload = DummyUpload(file_path)
        text = extract_text(upload)
        result = extract_quote("Vendor Beta", file_path.name, text, self.cat_records)

        self.assertEqual(result["vendor"], "Vendor Beta")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["items"]), 30)
        self.assertEqual(result["items_extracted"], 30)
        self.assertTrue(len(result["payment_terms"]) > 0)
        self.assertEqual(result["delivery_days"], 10)

        for item in result["items"]:
            self.assertTrue(item["item_id"].startswith("PKG-"))
            self.assertIsNotNone(item["quoted_price"])
            self.assertGreater(item["quoted_price"], 0)
            self.assertEqual(item["confidence"], 1.0)
            self.assertGreater(len(item["source_evidence"]), 0)

    def test_vendor_gamma_docx(self):
        file_path = Path("sample_docs/vendor_gamma_quotation.docx")
        self.assertTrue(file_path.exists(), f"Sample file not found: {file_path}")

        upload = DummyUpload(file_path)
        text = extract_text(upload)
        result = extract_quote("Vendor Gamma", file_path.name, text, self.cat_records)

        self.assertEqual(result["vendor"], "Vendor Gamma")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["items"]), 30)
        self.assertEqual(result["items_extracted"], 30)
        self.assertEqual(result["delivery_days"], 12)

        for item in result["items"]:
            self.assertTrue(item["item_id"].startswith("PKG-"))
            self.assertIsNotNone(item["quoted_price"])
            self.assertGreater(item["quoted_price"], 0)
            self.assertEqual(item["confidence"], 1.0)
            self.assertGreater(len(item["source_evidence"]), 0)

    def test_vendor_delta_png(self):
        file_path = Path("sample_docs/vendor_delta_quotation.png")
        self.assertTrue(file_path.exists(), f"Sample file not found: {file_path}")

        upload = DummyUpload(file_path)
        text = extract_text(upload)
        result = extract_quote("Vendor Delta", file_path.name, text, self.cat_records)

        self.assertEqual(result["vendor"], "Vendor Delta")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["items"]), 30)
        self.assertEqual(result["items_extracted"], 30)
        self.assertEqual(result["delivery_days"], 15)

        for item in result["items"]:
            self.assertTrue(item["item_id"].startswith("PKG-"))
            self.assertIsNotNone(item["quoted_price"])
            self.assertGreater(item["quoted_price"], 0)
            self.assertGreaterEqual(item["confidence"], 0.9)
            self.assertGreater(len(item["source_evidence"]), 0)

    def test_vendor_epsilon_txt(self):
        file_path = Path("sample_docs/vendor_epsilon_quotation.txt")
        self.assertTrue(file_path.exists(), f"Sample file not found: {file_path}")

        upload = DummyUpload(file_path)
        text = extract_text(upload)
        result = extract_quote("Vendor Epsilon", file_path.name, text, self.cat_records)

        self.assertEqual(result["vendor"], "Vendor Epsilon")
        self.assertEqual(result["currency"], "INR")
        self.assertEqual(len(result["items"]), 27)
        self.assertEqual(result["items_extracted"], 27)
        self.assertEqual(result["delivery_days"], 21)

        extracted_ids = set(item["item_id"] for item in result["items"])
        all_catalog_ids = set(f"PKG-{i:03d}" for i in range(1, 31))
        missing_ids = sorted(all_catalog_ids - extracted_ids)

        self.assertEqual(missing_ids, ["PKG-028", "PKG-029", "PKG-030"])

        for item in result["items"]:
            self.assertTrue(item["item_id"].startswith("PKG-"))
            self.assertIsNotNone(item["quoted_price"])
            self.assertGreater(item["quoted_price"], 0)
            self.assertGreater(len(item["source_evidence"]), 0)

    def test_aggregate_147_items(self):
        sample_files = [
            ("Vendor Alpha", "sample_docs/vendor_alpha_quotation.xlsx"),
            ("Vendor Beta", "sample_docs/vendor_beta_quotation.pdf"),
            ("Vendor Gamma", "sample_docs/vendor_gamma_quotation.docx"),
            ("Vendor Delta", "sample_docs/vendor_delta_quotation.png"),
            ("Vendor Epsilon", "sample_docs/vendor_epsilon_quotation.txt"),
        ]

        all_extractions = []
        total_valid_items = 0

        for vendor_name, file_rel in sample_files:
            p = Path(file_rel)
            upload = DummyUpload(p)
            text = extract_text(upload)
            ext = extract_quote(vendor_name, p.name, text, self.cat_records)
            all_extractions.append(ext)
            total_valid_items += len(ext["items"])

        self.assertEqual(total_valid_items, 147, f"Expected 147 total items, got {total_valid_items}")

        # Normalization test
        norm_df = normalize_quotes(all_extractions, self.cat_df)
        self.assertEqual(len(norm_df), 147)
        self.assertEqual(norm_df["normalized_price_native"].notna().sum(), 147)


if __name__ == "__main__":
    unittest.main()
