import unittest
from src.catalog import catalog_df
from src.ai import (
    build_default_rfx,
    compile_rfx_markdown,
    regenerate_rfx_section,
    generate_rfx
)


class TestRFxGeneration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.catalog = catalog_df()
        cls.cat_records = cls.catalog.to_dict(orient="records")
        cls.buyer_brief = (
            "Sourcing 30 corrugated packaging SKUs for high-volume automotive manufacturing operations. "
            "Vendors must meet strict compression and bursting strength standards with JIT delivery."
        )

    def test_default_rfx_contains_12_sections(self):
        rfx = build_default_rfx(self.buyer_brief, self.cat_records)
        self.assertEqual(len(rfx["sections"]), 12)
        self.assertEqual(rfx["sections_count"], 12)
        self.assertEqual(rfx["catalog_count"], 30)

        expected_titles = [
            "1. RFx Title and Reference",
            "2. Procurement Background and Objective",
            "3. Scope of Supply",
            "4. Detailed Technical Specifications",
            "5. Vendor Quotation Instructions",
            "6. Quality and Compliance Questionnaire",
            "7. Delivery and Logistics Requirements",
            "8. Commercial Requirements",
            "9. Vendor Submission Requirements",
            "10. Evaluation Criteria",
            "11. Exceptions and Deviations",
            "12. Important Notes and Assumptions"
        ]
        for idx, sec in enumerate(rfx["sections"]):
            self.assertEqual(sec["title"], expected_titles[idx])
            self.assertTrue(len(sec["content"]) > 30)

    def test_all_30_catalog_items_present_in_schedule(self):
        rfx = build_default_rfx(self.buyer_brief, self.cat_records)
        text = rfx["rfx_text"]

        self.assertIn("Appendix A: Complete 30-Item Sourcing Schedule", text)
        for i in range(1, 31):
            sku = f"PKG-{i:03d}"
            self.assertIn(sku, text, f"Missing SKU {sku} in compiled RFx text")

    def test_questionnaire_contains_at_least_8_questions(self):
        rfx = build_default_rfx(self.buyer_brief, self.cat_records)
        self.assertGreaterEqual(len(rfx["questionnaire"]), 8)
        
        # Verify coverage of critical procurement areas
        q_text = " ".join(rfx["questionnaire"]).lower()
        self.assertTrue("iso" in q_text or "certification" in q_text)
        self.assertTrue("fsc" in q_text or "sustainable" in q_text)
        self.assertTrue("capacity" in q_text)
        self.assertTrue("bursting" in q_text or "testing" in q_text or "bct" in q_text)
        self.assertTrue("defect" in q_text or "ppm" in q_text or "rma" in q_text)
        self.assertTrue("lead time" in q_text)
        self.assertTrue("sample" in q_text)
        self.assertTrue("reference" in q_text)

    def test_corrugated_packaging_procurement_rules(self):
        rfx = build_default_rfx(self.buyer_brief, self.cat_records)
        text = rfx["rfx_text"].lower()

        # Check currency is INR (₹)
        self.assertTrue("inr" in text or "₹" in text)
        # Check dimensional standard
        self.assertIn("internal dimensions", text)
        # Check bursting strength and flute requirements
        self.assertIn("bursting strength", text)
        self.assertIn("flute", text)
        # Check commercial elements
        self.assertIn("gst", text)
        self.assertIn("freight", text)
        self.assertIn("payment terms", text)
        self.assertIn("moq", text)

    def test_compile_rfx_markdown_reflects_section_edits(self):
        rfx = build_default_rfx(self.buyer_brief, self.cat_records)
        custom_clause = "SPECIAL CLAUSE: All corrugated cartons must be tested for Cobb value under 40 g/m2."
        rfx["sections"][3]["content"] = custom_clause

        recompiled = compile_rfx_markdown(rfx, self.cat_records)
        self.assertIn(custom_clause, recompiled)

    def test_generate_rfx_fallback_and_structure(self):
        rfx = generate_rfx(self.buyer_brief, self.cat_records)
        self.assertIn("rfx_title", rfx)
        self.assertIn("rfx_text", rfx)
        self.assertIn("sections", rfx)
        self.assertEqual(len(rfx["sections"]), 12)
        self.assertGreaterEqual(len(rfx["questionnaire"]), 8)
        self.assertEqual(rfx["catalog_count"], 30)


if __name__ == "__main__":
    unittest.main()
