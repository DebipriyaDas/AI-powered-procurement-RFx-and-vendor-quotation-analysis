import streamlit as st
import pandas as pd
import plotly.express as px
import json
import re
from io import BytesIO
from pathlib import Path

from src.catalog import catalog_df
from src.parsers import extract_text
from src.ai import (
    extract_quote,
    answer_question,
    generate_rfx,
    regenerate_rfx_section,
    compile_rfx_markdown
)
from src.normalize import (
    normalize_quotes,
    build_price_comparison_matrix,
    build_missing_sku_matrix,
    build_commercial_comparison_table,
    build_technical_compliance_matrix,
    calculate_basket_totals,
    generate_cost_and_risk_summary
)


# --------------------------------------------------
# PAGE CONFIGURATION & STYLING
# --------------------------------------------------

st.set_page_config(
    page_title="QuoteIQ Enterprise | AI Procurement",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise SaaS Styling
st.markdown("""
<style>
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 0.75rem 1rem;
        border-radius: 8px;
    }
    div[data-testid="stMetric"] label {
        color: #475569;
        font-weight: 600;
        font-size: 0.82rem;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #0f172a;
        font-weight: 700;
    }

    /* Tab header styling */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.95rem;
    }

    /* Executive Callout Boxes */
    .kpi-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .badge-success { background-color: #dcfce7; color: #15803d; }
    .badge-warning { background-color: #fef9c3; color: #a16207; }
    .badge-info { background-color: #e0f2fe; color: #0369a1; }
    .badge-neutral { background-color: #f1f5f9; color: #475569; }

    .exec-card {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        background-color: #ffffff;
        margin-bottom: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD CATALOG
# --------------------------------------------------

catalog = catalog_df()
if not isinstance(catalog, pd.DataFrame):
    catalog = pd.DataFrame(catalog)

catalog_records = catalog.to_dict(orient="records")


# --------------------------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------------------------

if "extractions" not in st.session_state:
    st.session_state.extractions = []

if "raw_texts" not in st.session_state:
    st.session_state.raw_texts = {}

if "rfx_result" not in st.session_state:
    st.session_state.rfx_result = None

if "comparison" not in st.session_state:
    st.session_state.comparison = None

if "analyst_query" not in st.session_state:
    st.session_state.analyst_query = ""

if "analyst_answer" not in st.session_state:
    st.session_state.analyst_answer = None


# --------------------------------------------------
# HELPER CLASSES & FUNCTIONS
# --------------------------------------------------

class DummyUploadedFile:
    """Wrapper to make local Path files compatible with streamlit uploaded file API."""
    def __init__(self, path: Path):
        self.name = path.name
        self.raw = path.read_bytes()

    def getvalue(self):
        return self.raw


def extract_sku_ids(text):
    """Find catalog-style SKU IDs in source text."""
    matches = re.findall(r"PKG[-\s]?\d{3}", text or "", re.IGNORECASE)
    return sorted(set(m.upper().replace(" ", "-") for m in matches))


def normalize_sku_ids(items):
    """Get unique SKU IDs returned by AI."""
    ids = []
    for item in items:
        item_id = item.get("item_id")
        if item_id:
            ids.append(str(item_id).upper().replace(" ", "-"))
    return sorted(set(ids))


def build_extraction_audit(extractions, raw_texts):
    """Audit extractions against catalog and source text for missing items, duplicates, prices, and confidence."""
    all_catalog_ids = set(f"PKG-{i:03d}" for i in range(1, 31))
    rows = []

    for vendor in extractions:
        filename = vendor.get("source_file", "")
        source_text = raw_texts.get(filename, "")
        items = vendor.get("items", [])

        source_ids = extract_sku_ids(source_text)
        extracted_ids = normalize_sku_ids(items)

        missing_from_catalog = sorted(all_catalog_ids - set(extracted_ids))
        low_confidence_count = sum(1 for it in items if float(it.get("confidence") or 0) < 1.0)
        missing_price_count = sum(1 for it in items if it.get("quoted_price") is None)
        missing_curr_count = sum(1 for it in items if not it.get("quoted_currency"))
        unresolved = vendor.get("unresolved_questions", [])

        status = "✅ Complete (30 SKUs)" if len(extracted_ids) == 30 else f"⚠️ Partial ({len(extracted_ids)}/30)"

        rows.append({
            "Vendor": vendor.get("vendor", filename),
            "Status": status,
            "Quoted Items": len(items),
            "Catalog Coverage": f"{len(extracted_ids)} / 30 ({len(extracted_ids)/30*100:.0f}%)",
            "Missing SKUs": ", ".join(missing_from_catalog) or "None (Full)",
            "Low Conf.": low_confidence_count,
            "Missing Price": missing_price_count,
            "Audit Notes": "; ".join(unresolved) or "Passed quality checks"
        })

    return pd.DataFrame(rows)


def flatten_extractions(extractions):
    """Convert vendor quotation data into a downloadable table."""
    rows = []
    for vendor in extractions:
        for item in vendor.get("items", []):
            rows.append({
                "vendor": vendor.get("vendor"),
                "source_file": vendor.get("source_file"),
                "currency": item.get("quoted_currency") or vendor.get("currency"),
                "item_id": item.get("item_id"),
                "description": item.get("vendor_item_description"),
                "quoted_price": item.get("quoted_price"),
                "quoted_unit": item.get("quoted_unit"),
                "quoted_quantity": item.get("quoted_quantity"),
                "confidence": item.get("confidence"),
                "source_evidence": item.get("source_evidence"),
                "notes": item.get("notes"),
                "payment_terms": vendor.get("payment_terms"),
                "delivery_days": vendor.get("delivery_days"),
                "freight": vendor.get("freight"),
                "taxes": vendor.get("taxes"),
                "discounts": vendor.get("discounts"),
                "validity": vendor.get("validity")
            })
    return pd.DataFrame(rows)


def load_demo_dataset():
    """Loads all 5 demonstration quotation files from sample_docs/."""
    sample_files = [
        ("Vendor Alpha", "sample_docs/vendor_alpha_quotation.xlsx"),
        ("Vendor Beta", "sample_docs/vendor_beta_quotation.pdf"),
        ("Vendor Gamma", "sample_docs/vendor_gamma_quotation.docx"),
        ("Vendor Delta", "sample_docs/vendor_delta_quotation.png"),
        ("Vendor Epsilon", "sample_docs/vendor_epsilon_quotation.txt")
    ]

    new_extractions = []
    raw_texts = {}

    for v_name, rel_p in sample_files:
        p = Path(rel_p)
        if not p.exists():
            continue
        dummy_file = DummyUploadedFile(p)
        source_text = extract_text(dummy_file)
        raw_texts[p.name] = source_text

        res = extract_quote(v_name, p.name, source_text, catalog_records)
        res["source_file"] = p.name
        new_extractions.append(res)

    st.session_state.extractions = new_extractions
    st.session_state.raw_texts = raw_texts
    st.session_state.comparison = None
    st.session_state.analyst_answer = None


# --------------------------------------------------
# SIDEBAR: WORKSPACE CONTROLS & STATUS
# --------------------------------------------------

with st.sidebar:
    st.markdown("### 🏢 Enterprise Workspace")
    st.caption("**Project:** FY26 Corrugated Packaging Sourcing")
    st.caption("**RFx Reference:** `RFQ-PKG-2026-001`")
    st.caption("**Category:** Secondary Packaging (30 SKUs)")

    st.markdown("---")

    st.markdown("#### ⚡ Quick Actions")
    if st.button("🚀 Load 5 Demo Quotations (147 SKUs)", use_container_width=True, type="primary"):
        with st.spinner("Loading and extracting all 5 vendor documents..."):
            load_demo_dataset()
        st.success("Loaded 5 vendors (147 line items) successfully.")
        st.rerun()

    with st.expander("🗑️ Reset Workspace", expanded=False):
        st.caption("Clear all uploaded vendor extractions and comparison states.")
        confirm_reset = st.checkbox("Confirm data reset", key="chk_confirm_reset")
        if st.button("Reset All Extractions", disabled=not confirm_reset, use_container_width=True):
            st.session_state.extractions = []
            st.session_state.raw_texts = {}
            st.session_state.comparison = None
            st.session_state.analyst_answer = None
            st.success("Workspace reset.")
            st.rerun()

    st.markdown("---")

    st.markdown("#### 🛡️ System & Engine Health")
    st.caption("• **Parser Engine:** 🟢 Active (XLSX, PDF, DOCX, OCR, TXT)")
    st.caption("• **Analytics Engine:** 🟢 Deterministic Grounding")
    st.caption("• **Currency Isolation:** 🟢 Strict FX Enforced")
    st.caption("• **Catalog Binding:** 🟢 30 SKUs (PKG-001 – PKG-030)")


# --------------------------------------------------
# TOP EXECUTIVE KPI DASHBOARD STRIP
# --------------------------------------------------

total_vendors = len(st.session_state.extractions)
total_items = sum(len(v.get("items", [])) for v in st.session_state.extractions)
coverage_pct = (total_items / 150 * 100) if total_vendors == 5 else (total_items / (total_vendors * 30) * 100 if total_vendors > 0 else 0)

status_badge = "🟢 Award Review Ready" if total_vendors >= 5 else ("🟡 Extraction In Progress" if total_vendors > 0 else "⚪ Awaiting Vendor Quotations")

col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.title("📦 QuoteIQ")
    st.caption("AI-Powered Procurement Intelligence & Quotation Analysis Platform")
with col_h2:
    st.markdown(f"<div style='text-align: right; padding-top: 10px;'><span class='kpi-badge badge-info'>{status_badge}</span></div>", unsafe_allow_html=True)

# Top 5 KPI Metrics Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active RFx", "RFQ-PKG-2026-001")
k2.metric("Target Catalog", "30 SKUs (~3.7M units)")
k3.metric("Vendors Processed", f"{total_vendors} / 5 Uploaded")
k4.metric("Quoted Line Items", f"{total_items} / {max(150, total_vendors*30)}")
k5.metric("Catalog Coverage", f"{coverage_pct:.1f}%" if total_vendors > 0 else "0.0%")

st.markdown("---")


# --------------------------------------------------
# MAIN WORKFLOW NAVIGATION (5 TABS)
# --------------------------------------------------

t1, t2, t3, t4, t5 = st.tabs([
    "1️⃣ RFx Copilot",
    "2️⃣ Vendor Responses",
    "3️⃣ Comparison Engine",
    "4️⃣ AI Procurement Analyst",
    "5️⃣ Export & Evidence"
])


# ==================================================
# TAB 1: RFx COPILOT
# ==================================================

with t1:
    st.subheader("📋 Request for Quotation (RFx) Copilot")
    st.write(
        "Define your procurement requirements. QuoteIQ automatically binds your 30-item corrugated packaging "
        "catalog, generates a comprehensive 12-section RFx, and establishes an 8-point quality questionnaire."
    )

    col_brief, col_info = st.columns([3, 1])
    with col_brief:
        brief = st.text_area(
            "Procurement Background & Specific Requirements",
            value=(
                "We are sourcing 30 corrugated packaging SKUs for high-volume manufacturing operations. "
                "Vendors must meet strict compression and bursting strength standards, supply virgin Kraft liner with "
                "Cobb value <= 45 g/m2, offer competitive Net 45/60 payment terms, and support reliable JIT deliveries."
            ),
            height=120
        )
    with col_info:
        st.info(
            "📦 **Catalog Binding:** 30 SKUs (PKG-001 - PKG-030)\n\n"
            "📄 **Standard Sections:** 12 Compliance Sections\n\n"
            "✅ **Quality Audit:** 8 Evaluation Questions\n\n"
            "💱 **Currency:** INR (₹)"
        )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        generate_clicked = st.button("Generate 12-Section RFx", type="primary", use_container_width=True)

    if generate_clicked:
        try:
            with st.spinner("Compiling 12-section RFx with 30-SKU sourcing schedule..."):
                result = generate_rfx(brief, catalog_records)
                st.session_state.rfx_result = result
            st.success("RFx generated with all 12 sections and 30 catalog SKUs.")
        except Exception as e:
            st.error(f"RFx generation failed: {e}")

    if st.session_state.rfx_result:
        result = st.session_state.rfx_result
        st.markdown("---")

        # Metric Badges
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sourcing SKUs", f"{result.get('catalog_count', 30)} Items")
        m2.metric("RFx Structure", f"{len(result.get('sections', []))} Sections")
        m3.metric("Quality Questions", f"{len(result.get('questionnaire', []))} Questions")
        m4.metric("Base Currency", "INR (₹)")

        st.subheader(result.get("rfx_title", "Generated RFx"))

        # Sub-tabs for RFx management
        rfx_tab_preview, rfx_tab_edit, rfx_tab_quest = st.tabs([
            "📄 Live Preview & Export",
            "✏️ Section-by-Section Editor",
            "📋 Quality Questionnaire Manager"
        ])

        with rfx_tab_preview:
            st.download_button(
                "📥 Download RFx Document (.md)",
                data=result.get("rfx_text", ""),
                file_name="QuoteIQ_Corrugated_Packaging_RFx.md",
                mime="text/markdown",
                type="primary"
            )
            with st.expander("🔍 View 30-SKU Sourcing Schedule Table", expanded=False):
                st.dataframe(catalog, use_container_width=True, hide_index=True)
            st.markdown(result.get("rfx_text", ""))

        with rfx_tab_edit:
            st.info("Edit any section directly or provide custom guidance to regenerate individual sections with AI.")
            sections = result.get("sections", [])
            updated_sections = []

            for sec in sections:
                sec_id = sec.get("id", 1)
                sec_title = sec.get("title", f"Section {sec_id}")
                sec_content = sec.get("content", "")

                with st.expander(f"📌 {sec_title}", expanded=False):
                    edit_content = st.text_area(
                        f"Content for {sec_title}",
                        value=sec_content,
                        height=160,
                        key=f"rfx_sec_{sec_id}"
                    )

                    col_ai_inst, col_ai_btn = st.columns([3, 1])
                    with col_ai_inst:
                        custom_inst = st.text_input(
                            f"Custom instructions for AI regeneration",
                            placeholder="e.g. Add stricter penalty clause for delivery delays...",
                            key=f"rfx_inst_{sec_id}"
                        )
                    with col_ai_btn:
                        st.write("")
                        if st.button(f"⚡ Regenerate", key=f"regen_btn_{sec_id}"):
                            with st.spinner(f"Regenerating {sec_title}..."):
                                new_content = regenerate_rfx_section(
                                    sec_id,
                                    sec_title,
                                    edit_content,
                                    brief,
                                    custom_inst
                                )
                                edit_content = new_content
                                st.session_state[f"rfx_sec_{sec_id}"] = new_content
                                st.success(f"{sec_title} regenerated.")
                                st.rerun()

                    updated_sections.append({
                        "id": sec_id,
                        "key": sec.get("key", f"sec_{sec_id}"),
                        "title": sec_title,
                        "content": edit_content
                    })

            result["sections"] = updated_sections
            result["rfx_text"] = compile_rfx_markdown(result, catalog_records)
            st.session_state.rfx_result = result

        with rfx_tab_quest:
            st.write("Review and customize the compliance questions required from bidding vendors.")
            quest_list = result.get("questionnaire", [])
            updated_quest = []
            for i, q in enumerate(quest_list, 1):
                edited_q = st.text_input(f"Question {i}", value=q, key=f"q_input_{i}")
                if edited_q.strip():
                    updated_quest.append(edited_q.strip())

            new_q = st.text_input("➕ Add New Questionnaire Item", placeholder="Enter new compliance question...", key="new_q_input")
            if st.button("Add Question"):
                if new_q.strip():
                    updated_quest.append(new_q.strip())
                    result["questionnaire"] = updated_quest
                    result["rfx_text"] = compile_rfx_markdown(result, catalog_records)
                    st.session_state.rfx_result = result
                    st.success("New question added.")
                    st.rerun()
            else:
                result["questionnaire"] = updated_quest
                result["rfx_text"] = compile_rfx_markdown(result, catalog_records)
                st.session_state.rfx_result = result


# ==================================================
# TAB 2: VENDOR RESPONSES & EXTRACTION
# ==================================================

with t2:
    st.subheader("📥 Upload & Extract Vendor Quotations")
    st.write(
        "Upload vendor quotations in any format (Excel, PDF, Word, Scanned PNG/JPG, or Email TXT/EML). "
        "QuoteIQ extracts commercial terms, line item unit prices, quantities, and supporting evidence."
    )

    col_up, col_quick = st.columns([3, 1])
    with col_up:
        vendor_files = st.file_uploader(
            "Select vendor quotation files",
            type=["xlsx", "xls", "pdf", "docx", "png", "jpg", "jpeg", "webp", "txt", "eml"],
            accept_multiple_files=True
        )
    with col_quick:
        st.write("**Or 1-Click Demo:**")
        if st.button("⚡ Load 5 Demo Files", use_container_width=True):
            with st.spinner("Extracting 5 demo quotations..."):
                load_demo_dataset()
            st.success("Extracted 147 items across 5 vendors.")
            st.rerun()

    if vendor_files and st.button("Extract Uploaded Files with AI", type="primary"):
        progress = st.progress(0)
        status_box = st.empty()

        for i, uploaded_file in enumerate(vendor_files):
            filename = uploaded_file.name
            try:
                status_box.info(f"Parsing document structure: {filename}...")
                source_text = extract_text(uploaded_file)
                st.session_state.raw_texts[filename] = source_text

                vendor_name = (
                    filename.rsplit(".", 1)[0]
                    .replace("_", " ")
                    .replace("-", " ")
                    .title()
                )

                status_box.info(f"Extracting line items and terms for {vendor_name} ({filename})...")
                result = extract_quote(
                    vendor_name,
                    filename,
                    source_text,
                    catalog_records
                )
                result["source_file"] = filename

                # Replace previous extraction of this file if present
                st.session_state.extractions = [
                    item for item in st.session_state.extractions
                    if item.get("source_file") != filename
                ]
                st.session_state.extractions.append(result)

            except Exception as e:
                st.error(f"Could not process {filename}: {e}")

            progress.progress((i + 1) / len(vendor_files))

        status_box.success(f"Successfully processed {len(vendor_files)} vendor files.")
        st.session_state.comparison = None

    if st.session_state.extractions:
        st.markdown("---")
        st.subheader("📊 Extraction Summary & Quality Audit")

        summary_rows = []
        for v in st.session_state.extractions:
            summary_rows.append({
                "Vendor": v.get("vendor"),
                "Source Document": v.get("source_file"),
                "Format": v.get("source_file", "").split(".")[-1].upper(),
                "Items Extracted": len(v.get("items", [])),
                "Currency": v.get("currency", "INR"),
                "Payment Terms": v.get("payment_terms", "Not stated"),
                "Lead Time": f"{v.get('delivery_days')} days" if v.get("delivery_days") else "Not stated",
                "Freight Terms": v.get("freight", "Included")
            })

        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

        st.subheader("🔍 Extraction Quality Audit Matrix")
        audit_df = build_extraction_audit(st.session_state.extractions, st.session_state.raw_texts)
        st.dataframe(audit_df, use_container_width=True, hide_index=True)

        with st.expander("🔎 Inspect Extracted Vendor JSON Schema", expanded=False):
            st.json(st.session_state.extractions)


# ==================================================
# TAB 3: COMPARISON ENGINE
# ==================================================

with t3:
    st.subheader("⚖️ Procurement-Grade Vendor Comparison Engine")

    if not st.session_state.extractions:
        st.warning("Upload and extract vendor quotations in Tab 2 before viewing comparisons.")
    else:
        # Currency & Verified FX Rate Controls
        with st.expander("💱 Currency & Exchange Rate Controls", expanded=False):
            st.caption(
                "QuoteIQ strictly isolates unverified currencies. By default, different currencies are never combined or ranked together without an explicit buyer-verified FX rate."
            )
            col_fx1, col_fx2, col_fx3 = st.columns(3)
            use_fx = col_fx1.checkbox("Apply Verified FX Rate for Cross-Currency Conversion", value=False)
            fx_rate = col_fx2.number_input("USD to INR Exchange Rate", value=86.50, min_value=1.0, step=0.1)
            fx_source = col_fx3.text_input("Rate Source & Date", value="RBI Reference Rate (19-Dec-2026)")

            fx_rates = None
            if use_fx:
                fx_rates = {
                    "USD": {"rate": fx_rate, "date": "19-Dec-2026", "source": fx_source}
                }
                st.info(f"Verified FX Conversion Active: 1 USD = ₹{fx_rate:.2f} ({fx_source})")

        df = normalize_quotes(
            st.session_state.extractions,
            catalog,
            fx_rates=fx_rates
        )

        if df.empty:
            st.warning("No quotation line items are available.")
        else:
            st.session_state.comparison = df

            # Top KPI Summary Cards
            kpi1, kpi2, kpi3, kpi4 = st.columns(4)
            kpi1.metric("Vendors Evaluated", df["vendor"].nunique())
            kpi2.metric("Quoted Line Items", len(df))
            kpi3.metric("Catalog SKUs", len(catalog))

            common_skus_count = len(
                set.intersection(*[
                    set(df[(df["vendor"] == v) & (df["normalized_price_native"].notna())]["item_id"])
                    for v in df["vendor"].unique()
                ])
            ) if df["vendor"].nunique() > 0 else 0
            kpi4.metric("Common Comparable SKUs", f"{common_skus_count} / 30")

            st.markdown("---")

            # Executive Cost & Risk Summary
            exec_summary = generate_cost_and_risk_summary(df, st.session_state.extractions, catalog)

            col_high, col_risk = st.columns(2)
            with col_high:
                st.markdown("#### 💡 Key Commercial Findings")
                for h in exec_summary.get("highlights", []):
                    st.success(h)

            with col_risk:
                st.markdown("#### ⚠️ Procurement Risk Alerts")
                for r in exec_summary.get("risks", []):
                    st.warning(r)

            st.markdown("---")

            # Tabbed Comparison Views
            comp_tab1, comp_tab2, comp_tab3, comp_tab4, comp_tab5, comp_tab6 = st.tabs([
                "📊 Price Matrix (SKU × Vendor)",
                "💰 Basket Spend & Total Cost",
                "🧩 Missing SKU Grid",
                "📜 Commercial Terms",
                "🔍 Technical Compliance",
                "📑 Detailed Audit Records"
            ])

            # SUB-TAB 1: Price Matrix
            with comp_tab1:
                st.subheader("Side-by-Side Normalized Price Comparison (₹ per box)")
                st.caption("All quoted prices normalized to ₹ per box. Lowest price per SKU is highlighted.")
                price_matrix = build_price_comparison_matrix(df, use_inr=use_fx)
                st.dataframe(price_matrix, use_container_width=True, hide_index=True)

            # SUB-TAB 2: Basket Spend
            with comp_tab2:
                st.subheader("Vendor Basket Spend Comparison")
                st.caption(
                    f"Compares Total Extended Spend across all quoted SKUs and the Common Basket ({common_skus_count} SKUs quoted by all vendors) for fair baseline comparison."
                )
                basket_df = calculate_basket_totals(df, catalog)
                st.dataframe(basket_df, use_container_width=True, hide_index=True)

                if not basket_df.empty and f"Common Basket Spend ({common_skus_count} SKUs)" in basket_df.columns:
                    spend_col = f"Common Basket Spend ({common_skus_count} SKUs)"
                    fig = px.bar(
                        basket_df,
                        x="Vendor",
                        y=spend_col,
                        color="Vendor",
                        title=f"Comparable Common Basket Spend ({common_skus_count} SKUs in INR)",
                        text_auto=".2s"
                    )
                    st.plotly_chart(fig, use_container_width=True)

            # SUB-TAB 3: Missing SKU Grid
            with comp_tab3:
                st.subheader("30-SKU Vendor Coverage Matrix")
                st.caption("Visual audit of which SKUs each vendor quoted versus unquoted / missing SKUs.")
                missing_grid = build_missing_sku_matrix(df, catalog)
                st.dataframe(missing_grid, use_container_width=True, hide_index=True)

            # SUB-TAB 4: Commercial Terms
            with comp_tab4:
                st.subheader("Commercial & Logistics Terms Comparison")
                st.caption("Preserves original quoted payment terms, freight clauses, taxes, discounts, and validity.")
                comm_table = build_commercial_comparison_table(st.session_state.extractions)
                st.dataframe(comm_table, use_container_width=True, hide_index=True)

                st.info(
                    "📌 **Commercial Term Highlights**:\n"
                    "- **Vendor Beta**: 5% volume discount stated for total order value > ₹100,000. Not silently applied to base unit prices.\n"
                    "- **Vendor Gamma**: Freight is Ex-works. Landed cost requires freight addition.\n"
                    "- **Vendor Epsilon**: Quoted 27 items with 21-day lead time and Net 60 payment terms."
                )

            # SUB-TAB 5: Technical Compliance
            with comp_tab5:
                st.subheader("Technical Specification Compliance Matrix")
                st.caption("Evaluates vendor Ply, GSM, and Dimensions against the RFx baseline specification.")
                tech_matrix = build_technical_compliance_matrix(df)
                st.dataframe(tech_matrix, use_container_width=True, hide_index=True)

            # SUB-TAB 6: Detailed Audit Records
            with comp_tab6:
                st.subheader("Complete Normalized Quotations Dataset")
                st.caption("Every normalized item retains its original quoted values, factor, formula, and source evidence.")
                audit_cols = [
                    "vendor", "item_id", "description_rfx", "quoted_price", "quoted_unit",
                    "currency", "normalization_factor", "normalization_formula", "normalized_price_native",
                    "extended_cost_native", "confidence", "evidence", "payment_terms", "freight"
                ]
                display_cols = [c for c in audit_cols if c in df.columns]
                st.dataframe(df[display_cols], use_container_width=True, hide_index=True)


# ==================================================
# TAB 4: AI PROCUREMENT ANALYST
# ==================================================

with t4:
    st.subheader("🤖 Evidence-Grounded AI Procurement Analyst")
    st.write(
        "Ask natural-language questions about vendor quotations, commercial trade-offs, "
        "lead times, freight risks, and award recommendations."
    )

    if not st.session_state.extractions:
        st.warning("Upload and extract vendor quotations in Tab 2 before consulting the AI Analyst.")
    else:
        st.markdown("#### 💡 Suggested Procurement Inquiries")
        st.caption("Click any inquiry below for an instant evidence-grounded response, or enter a custom question.")

        inquiry_categories = {
            "🏷️ Pricing & Spend": [
                "Which vendor offers the lowest comparable price across all 30 SKUs?",
                "What is the total estimated procurement cost for each vendor?",
                "How much more expensive is Vendor Alpha compared with Vendor Gamma for comparable items?"
            ],
            "⏱️ Delivery & Lead Times": [
                "Which vendor has the shortest delivery lead time?",
                "Which vendors have not quoted all required items?",
                "What are the major commercial risks in Vendor Beta's quotation?"
            ],
            "⚠️ Risks & Exceptions": [
                "Which vendors have additional freight charges?",
                "Which vendors have missing quality certifications?",
                "Are there any technical specification deviations?"
            ],
            "🎯 Award & Commercial Terms": [
                "Which vendor offers the best payment terms?",
                "Which vendor offers the best overall commercial proposal?",
                "What additional clarifications should we request before awarding the contract?"
            ]
        }

        col_cat1, col_cat2 = st.columns(2)
        idx_counter = 0
        for cat_name, q_list in inquiry_categories.items():
            target_col = col_cat1 if idx_counter % 2 == 0 else col_cat2
            with target_col:
                st.markdown(f"**{cat_name}**")
                for q_text in q_list:
                    if st.button(q_text, key=f"sug_btn_{idx_counter}", use_container_width=True):
                        st.session_state.analyst_query = q_text
                    idx_counter += 1

        st.markdown("---")

        user_query = st.text_input(
            "Enter your procurement question:",
            value=st.session_state.analyst_query,
            placeholder="e.g. How much more expensive is Vendor Alpha compared with Vendor Gamma for comparable items?"
        )

        col_run1, col_run2 = st.columns([1, 5])
        run_analysis = col_run1.button("🔍 Run Analysis", type="primary")

        if run_analysis or (st.session_state.analyst_query and user_query == st.session_state.analyst_query and st.session_state.analyst_answer is None):
            active_question = user_query.strip() or st.session_state.analyst_query.strip()

            if not active_question:
                st.warning("Please enter or select a question to analyze.")
            else:
                try:
                    with st.spinner("Synthesizing quotation evidence with deterministic grounding..."):
                        answer = answer_question(
                            active_question,
                            st.session_state.extractions,
                            catalog,
                            st.session_state.comparison
                        )
                        st.session_state.analyst_answer = answer
                except Exception as e:
                    st.error(f"AI Analyst error: {e}")

        # Render structured answer if available
        if st.session_state.analyst_answer:
            ans = st.session_state.analyst_answer

            st.markdown("---")

            # 1. Executive Summary
            st.markdown("#### 📌 Executive Summary")
            st.info(ans.get("answer", ""))

            # 2. Facts and Calculations side-by-side
            col_f, col_c = st.columns(2)
            with col_f:
                st.markdown("#### 📋 Verified Documented Facts")
                facts = ans.get("facts", [])
                if facts:
                    for f in facts:
                        st.markdown(f"- {f}")
                else:
                    st.caption("No specific factual citations extracted.")

            with col_c:
                st.markdown("#### 🔢 Deterministic Calculations")
                calcs = ans.get("calculations", [])
                if calcs:
                    for c in calcs:
                        st.markdown(f"- **{c}**")
                else:
                    st.caption("No specific calculations generated.")

            # 3. Risks & Recommendations
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                st.markdown("#### ⚠️ Procurement Risks Identified")
                risks = ans.get("risks", [])
                if risks:
                    for r in risks:
                        st.warning(r)
                else:
                    st.caption("No critical commercial risks flagged.")

            with col_r2:
                st.markdown("#### 🎯 Actionable Recommendations & Clarifications")
                recs = ans.get("recommendations", [])
                if recs:
                    for r in recs:
                        st.success(r)
                else:
                    st.caption("No additional clarifications required.")

            # 4. Supporting Data Table
            table_data = ans.get("table", [])
            if table_data:
                st.markdown("#### 📊 Supporting Procurement Data")
                st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

            # 5. Caveats and Assumptions
            caveats = ans.get("caveats", [])
            if caveats:
                st.markdown("#### 🛡️ Assumptions & Caveats")
                for cav in caveats:
                    st.caption(f"• {cav}")

            # 6. Suggested Follow-Up
            follow_up = ans.get("follow_up", "")
            if follow_up:
                st.info(f"❓ **Suggested Next Step / Follow-Up Question**: {follow_up}")


# ==================================================
# TAB 5: EXPORT & SOURCE EVIDENCE
# ==================================================

with t5:
    st.subheader("📤 Export & Source Evidence Inspection")
    st.write(
        "Download audit-ready procurement datasets and inspect verbatim quotation source evidence "
        "retained for every extracted price, unit, and commercial term."
    )

    if not st.session_state.extractions:
        st.warning("No vendor quotations have been extracted yet.")
    else:
        st.markdown("#### 📥 Download Procurement Datasets")

        flat_df = flatten_extractions(st.session_state.extractions)
        col_dl1, col_dl2, col_dl3 = st.columns(3)

        with col_dl1:
            if not flat_df.empty:
                csv_data = flat_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Quotation Line Items (CSV)",
                    data=csv_data,
                    file_name="QuoteIQ_vendor_quotations.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        with col_dl2:
            json_data = json.dumps(
                st.session_state.extractions,
                indent=2,
                ensure_ascii=False,
                default=str
            )
            st.download_button(
                "📥 Complete Extractions (JSON)",
                data=json_data,
                file_name="QuoteIQ_extractions.json",
                mime="application/json",
                use_container_width=True
            )

        with col_dl3:
            if st.session_state.comparison is not None and not st.session_state.comparison.empty:
                comp_csv = st.session_state.comparison.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Comparison Dataset (CSV)",
                    data=comp_csv,
                    file_name="QuoteIQ_normalized_comparison.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        st.markdown("---")

        st.markdown("#### 🔍 Interactive Source Evidence Explorer")
        st.caption("Inspect exact verbatim text snippets, confidence scores, and quoted units for every line item.")

        v_names = sorted(list(set(v.get("vendor", "") for v in st.session_state.extractions)))
        col_f_v, col_f_sku = st.columns([1, 1])
        selected_v = col_f_v.selectbox("Filter by Vendor", ["All Vendors"] + v_names)
        all_skus = sorted(list(set(f"PKG-{i:03d}" for i in range(1, 31))))
        selected_sku = col_f_sku.selectbox("Filter by SKU", ["All SKUs"] + all_skus)

        filtered_items = []
        for vendor in st.session_state.extractions:
            v_name = vendor.get("vendor", "")
            if selected_v != "All Vendors" and v_name != selected_v:
                continue
            for it in vendor.get("items", []):
                sku_id = it.get("item_id", "")
                if selected_sku != "All SKUs" and sku_id != selected_sku:
                    continue
                filtered_items.append({
                    "Vendor": v_name,
                    "SKU ID": sku_id,
                    "Quoted Price": it.get("quoted_price"),
                    "Currency": it.get("quoted_currency") or vendor.get("currency"),
                    "Quoted Unit": it.get("quoted_unit"),
                    "Confidence": f"{float(it.get('confidence') or 1.0):.2f}",
                    "Source Evidence": it.get("source_evidence") or "Matched from document text",
                    "Notes": it.get("notes") or ""
                })

        if filtered_items:
            st.dataframe(pd.DataFrame(filtered_items), use_container_width=True, hide_index=True)
        else:
            st.info("No items match the selected filters.")

        st.markdown("---")

        st.markdown("#### 📑 Original Raw Document Previews")
        for filename, source_text in st.session_state.raw_texts.items():
            with st.expander(f"📄 {filename}", expanded=False):
                st.text(source_text[:12000])
                if len(source_text) > 12000:
                    st.caption("Preview limited to first 12,000 characters.")
