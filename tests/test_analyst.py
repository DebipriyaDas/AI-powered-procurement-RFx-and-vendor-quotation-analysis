import unittest
from pathlib import Path
from src.catalog import catalog_df
from src.parsers import extract_text
from src.ai import extract_quote, compute_procurement_analytics, answer_question
from src.normalize import normalize_quotes


class DummyUpload:
    def __init__(self, path: Path):
        self.name = path.name
        self.raw = path.read_bytes()

    def getvalue(self):
        return self.raw


class TestProcurementAnalyst(unittest.TestCase):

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
        for v_name, rel_p in cls.sample_files:
            p = Path(rel_p)
            u = DummyUpload(p)
            text = extract_text(u)
            res = extract_quote(v_name, p.name, text, cls.cat_records)
            res["source_file"] = p.name
            cls.extractions.append(res)

        cls.norm_df = normalize_quotes(cls.extractions, cls.catalog)
        cls.analytics = compute_procurement_analytics(cls.extractions, cls.catalog, cls.norm_df)

    def test_compute_procurement_analytics_structure(self):
        self.assertIn("basket_summary", self.analytics)
        self.assertIn("coverage", self.analytics)
        self.assertIn("missing_skus", self.analytics)
        self.assertIn("lead_times", self.analytics)
        self.assertIn("payment_terms", self.analytics)
        self.assertIn("freight", self.analytics)
        self.assertIn("pairwise_comparisons", self.analytics)
        self.assertIn("risk_register", self.analytics)

    def test_alpha_vs_gamma_spend_calculation(self):
        # Alpha spend: 14,632,500; Gamma spend: 14,162,500; Diff: 470,000 (3.32%)
        alpha_gamma = next(
            p for p in self.analytics["pairwise_comparisons"]
            if (p["vendor_a"] == "Vendor Alpha" and p["vendor_b"] == "Vendor Gamma")
            or (p["vendor_a"] == "Vendor Gamma" and p["vendor_b"] == "Vendor Alpha")
        )
        self.assertAlmostEqual(abs(alpha_gamma["difference"]), 470000.0, places=2)
        self.assertAlmostEqual(abs(alpha_gamma["pct_difference"]), 3.32, places=1)
        self.assertEqual(alpha_gamma["common_skus_count"], 30)

    def test_lead_time_determination(self):
        lead_times = self.analytics["lead_times"]
        self.assertEqual(lead_times["Vendor Beta"], 10)
        self.assertEqual(lead_times["Vendor Gamma"], 12)
        self.assertEqual(lead_times["Vendor Alpha"], 14)
        self.assertEqual(lead_times["Vendor Delta"], 15)
        self.assertEqual(lead_times["Vendor Epsilon"], 21)

        # Fastest is Beta (10 days)
        fastest_vendor = min(lead_times, key=lead_times.get)
        self.assertEqual(fastest_vendor, "Vendor Beta")

    def test_missing_skus_determination(self):
        missing = self.analytics["missing_skus"]
        self.assertIn("Vendor Epsilon", missing)
        self.assertEqual(missing["Vendor Epsilon"], ["PKG-028", "PKG-029", "PKG-030"])
        self.assertNotIn("Vendor Alpha", missing)
        self.assertNotIn("Vendor Beta", missing)

    def test_freight_and_risk_register(self):
        risks = self.analytics["risk_register"]
        risk_vendors = [r["vendor"] for r in risks]
        self.assertIn("Vendor Gamma", risk_vendors)  # Ex-works
        self.assertIn("Vendor Epsilon", risk_vendors)  # Extra freight & missing SKUs

    def test_answer_question_grounding_schema(self):
        question = "Which vendor offers the shortest delivery lead time?"
        ans = answer_question(question, self.extractions, self.catalog, self.norm_df)

        self.assertIsInstance(ans, dict)
        self.assertIn("answer", ans)
        self.assertIn("facts", ans)
        self.assertIn("calculations", ans)
        self.assertIn("risks", ans)
        self.assertIn("recommendations", ans)
        self.assertIn("table", ans)
        self.assertIn("caveats", ans)
        self.assertIn("follow_up", ans)

        # Answer should mention Vendor Beta and 10 days
        ans_text = str(ans["answer"]) + " " + " ".join(str(f) for f in ans["facts"])
        self.assertIn("Beta", ans_text)


if __name__ == "__main__":
    unittest.main()
