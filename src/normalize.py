import re
import pandas as pd
import numpy as np


def clean_numeric_price(val):
    """Safely convert any numeric, string with currency, or comma-formatted price into a float or None."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val) if not pd.isna(val) and val > 0 else None

    val_str = str(val).strip()
    if not val_str or val_str.lower() in ("none", "nan", "null", "n/a", "na", "-", ""):
        return None

    # Discard negative price strings
    if re.search(r'-\s*\d', val_str):
        return None

    match = re.search(r'[\d,]+(?:\.\d+)?', val_str)
    if not match:
        return None

    num_str = match.group(0).replace(',', '')
    try:
        f = float(num_str)
        return f if f > 0 else None
    except (ValueError, TypeError):
        return None


def parse_unit_factor(unit_str):
    """
    Parse a quoted unit string into a normalization multiplier (to convert to 1 base box/unit).
    Returns (factor, standard_unit_name, status).
    """
    if not unit_str or not isinstance(unit_str, str):
        return 1.0, "box", "Normalized"

    u = unit_str.lower().strip()

    # Exact or compound 'per 1000' checks (must check 1000 before 100)
    if any(k in u for k in ("per 1000", "per 1,000", "/1000", "/1,000", "1000 pcs", "1000 boxes", "1,000 boxes", "thousand", "per thousand", "k pcs", "1k pcs")):
        return 1000.0, "per 1,000 boxes", "Normalized"

    # Exact or compound 'per 100' checks
    if any(k in u for k in ("per 100", "/100", "100 pcs", "100 boxes", "hundred", "per hundred", "cwt")):
        return 100.0, "per 100 boxes", "Normalized"

    # Base per unit / per box checks
    if any(k in u for k in ("per box", "box", "each", "unit", "per unit", "pcs", "piece", "per piece", "carton", "per carton", "ea")):
        return 1.0, "per box", "Normalized"

    # Digits in unit string (e.g. 'pack of 100', 'lot of 500')
    digit_match = re.search(r'\b(\d+)\b', u)
    if digit_match:
        val = float(digit_match.group(1))
        if val > 0:
            return val, f"pack of {int(val)}", "Normalized"

    return 1.0, u or "box", "Review unit"


def evaluate_technical_spec(notes, description, rfx_row):
    """
    Compare vendor specifications against catalog RFx baseline.
    Returns (compliance_status, spec_details, deviation_notes).
    """
    text = f"{notes} {description}".lower()
    rfx_ply = str(rfx_row.get("ply", "")).lower()
    rfx_gsm = str(rfx_row.get("gsm", "")).lower()
    rfx_dims = str(rfx_row.get("dimensions", "")).lower()

    deviations = []
    found_any_spec = False

    # Check Ply
    if "5-ply" in text or "5 ply" in text:
        found_any_spec = True
        if "3-ply" in rfx_ply:
            deviations.append(f"Quoted 5-ply (RFx requires {rfx_row.get('ply')})")
    elif "3-ply" in text or "3 ply" in text:
        found_any_spec = True
        if "5-ply" in rfx_ply:
            deviations.append(f"Quoted 3-ply (RFx requires {rfx_row.get('ply')})")

    # Check GSM
    gsm_match = re.search(r'(\d{3})\s*gsm', text)
    if gsm_match:
        found_any_spec = True
        quoted_gsm = int(gsm_match.group(1))
        rfx_gsm_val = int(rfx_row.get("gsm", 0))
        if quoted_gsm != rfx_gsm_val:
            deviations.append(f"Quoted {quoted_gsm} GSM (RFx requires {rfx_gsm_val} GSM)")

    if deviations:
        return "Deviates from requirement", "; ".join(deviations)
    elif found_any_spec or "corrugated carton" in text or rfx_row.get("item_id", "").lower() in text:
        return "Meets requirement", "Matches RFx baseline specification"
    else:
        return "Information missing", "Standard specification assumed; buyer review recommended"


def normalize_quotes(extractions, catalog, fx_rates=None):
    """
    Normalize prices, units, commercial terms, and technical specifications across all vendor extractions.
    Optionally applies verified FX rates when explicitly provided.
    """
    catalog_map = {row["item_id"]: row for _, row in catalog.iterrows()}
    rows = []

    for ex in extractions:
        vendor = ex.get("vendor", "Unknown")
        doc_currency = (ex.get("currency") or "INR").upper()
        doc_payment_terms = ex.get("payment_terms", "")
        doc_delivery_days = ex.get("delivery_days")
        doc_freight = ex.get("freight", "")
        doc_taxes = ex.get("taxes", "18% GST Extra")
        doc_discounts = ex.get("discounts", "None")
        doc_validity = ex.get("validity", "30 days")

        for item in ex.get("items", []):
            item_id = item.get("item_id")
            price = clean_numeric_price(item.get("quoted_price"))
            raw_unit = item.get("quoted_unit") or ""
            currency = (item.get("quoted_currency") or doc_currency).upper()
            notes = item.get("notes", "")
            desc = item.get("vendor_item_description", "")
            rfx_row = catalog_map.get(item_id, {})
            qty = int(item.get("quoted_quantity") or rfx_row.get("quantity", 0))

            # Unit factor calculation
            factor, std_unit, norm_status = parse_unit_factor(raw_unit)

            if price is not None and price > 0 and factor > 0:
                normalized_native = price / factor
                curr_symbol = "₹" if currency == "INR" else ("$" if currency == "USD" else f"{currency} ")
                if factor == 1.0:
                    formula = f"{curr_symbol}{price:,.2f} per box"
                else:
                    formula = f"{curr_symbol}{price:,.2f} / {int(factor)} = {curr_symbol}{normalized_native:,.2f} per box"
                status = "Normalized"
            else:
                normalized_native = None
                formula = "Unpriced / Invalid unit"
                status = "Unpriced" if price is None or price <= 0 else norm_status

            extended_cost_native = (normalized_native * qty) if normalized_native is not None and qty > 0 else None

            # FX Conversion (if verified rate provided)
            fx_converted = False
            fx_rate_applied = 1.0
            fx_details = "Native currency (No FX conversion)"
            normalized_inr = None

            if currency == "INR":
                normalized_inr = normalized_native
                extended_cost_inr = extended_cost_native
                fx_details = "Native INR"
            elif fx_rates and currency in fx_rates:
                rate_info = fx_rates[currency]
                fx_rate_applied = float(rate_info.get("rate", 1.0))
                normalized_inr = (normalized_native * fx_rate_applied) if normalized_native is not None else None
                extended_cost_inr = (normalized_inr * qty) if normalized_inr is not None and qty > 0 else None
                fx_converted = True
                fx_details = f"{currency} 1 = INR {fx_rate_applied:.2f} ({rate_info.get('source', 'Verified Rate')} on {rate_info.get('date', 'N/A')})"
            else:
                normalized_inr = None
                extended_cost_inr = None
                fx_details = f"Unconverted {currency} (No FX rate provided)"

            # Technical specification evaluation
            tech_status, tech_notes = evaluate_technical_spec(notes, desc, rfx_row)

            rows.append({
                "vendor": vendor,
                "source_file": ex.get("source_file", ""),
                "item_id": item_id,
                "vendor_description": desc,
                "quoted_price": price,
                "quoted_unit": raw_unit,
                "currency": currency,
                "normalization_factor": factor,
                "normalized_price_native": normalized_native,
                "extended_cost_native": extended_cost_native,
                "normalized_price_inr": normalized_inr,
                "extended_cost_inr": extended_cost_inr,
                "fx_converted": fx_converted,
                "fx_rate_applied": fx_rate_applied,
                "fx_details": fx_details,
                "normalization_formula": formula,
                "normalization_status": status,
                "technical_compliance": tech_status,
                "technical_deviation_notes": tech_notes,
                "confidence": item.get("confidence", 1.0),
                "evidence": item.get("source_evidence", ""),
                "notes": notes,
                "payment_terms": doc_payment_terms,
                "delivery_days": doc_delivery_days,
                "freight": doc_freight,
                "taxes": doc_taxes,
                "discounts": doc_discounts,
                "validity": doc_validity
            })

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.merge(
            catalog[["item_id", "description", "ply", "gsm", "dimensions", "quantity"]],
            on="item_id",
            how="left"
        )
        df = df.rename(columns={"description": "description_rfx"})
    return df


def build_price_comparison_matrix(normalized_df, use_inr=False):
    """
    Create a side-by-side SKU x Vendor price comparison matrix with lowest price highlighting.
    """
    if normalized_df.empty:
        return pd.DataFrame()

    price_col = "normalized_price_inr" if use_inr else "normalized_price_native"
    valid_df = normalized_df[normalized_df[price_col].notna()].copy()

    if valid_df.empty:
        return pd.DataFrame()

    pivot = valid_df.pivot_table(
        index=["item_id", "description_rfx", "quantity"],
        columns="vendor",
        values=price_col,
        aggfunc="first"
    ).reset_index()

    vendor_cols = [c for c in pivot.columns if c not in ("item_id", "description_rfx", "quantity")]

    if vendor_cols:
        pivot["Lowest Price"] = pivot[vendor_cols].min(axis=1)
        pivot["Lowest Vendor"] = pivot[vendor_cols].idxmin(axis=1)
        pivot["Price Spread (₹)"] = (pivot[vendor_cols].max(axis=1) - pivot[vendor_cols].min(axis=1)).round(2)

    return pivot


def build_missing_sku_matrix(normalized_df, catalog_df):
    """
    Generate a 30-SKU x Vendor matrix indicating Quoted vs Missing status per SKU.
    """
    all_skus = catalog_df[["item_id", "description", "quantity"]].copy()
    vendors = sorted(normalized_df["vendor"].unique()) if not normalized_df.empty else []

    quoted_set = set(zip(normalized_df["item_id"], normalized_df["vendor"]))

    matrix_rows = []
    for _, row in all_skus.iterrows():
        sku = row["item_id"]
        row_dict = {
            "Item ID": sku,
            "Description": row["description"],
            "Quantity": row["quantity"]
        }
        for v in vendors:
            if (sku, v) in quoted_set:
                v_rows = normalized_df[(normalized_df["item_id"] == sku) & (normalized_df["vendor"] == v)]
                if not v_rows.empty and pd.notna(v_rows.iloc[0]["normalized_price_native"]):
                    price = v_rows.iloc[0]["normalized_price_native"]
                    curr = v_rows.iloc[0]["currency"]
                    row_dict[v] = f"✓ Quoted ({curr} {price:.2f})"
                else:
                    row_dict[v] = "⚠️ Unpriced"
            else:
                row_dict[v] = "❌ Missing / No Quote"
        matrix_rows.append(row_dict)

    return pd.DataFrame(matrix_rows)


def build_commercial_comparison_table(extractions):
    """
    Generate side-by-side comparison table of commercial and logistics terms across vendors.
    """
    rows = []
    for ex in extractions:
        items = ex.get("items", [])
        valid_items = [it for it in items if clean_numeric_price(it.get("quoted_price")) is not None]
        rows.append({
            "Vendor": ex.get("vendor", "Unknown"),
            "Currency": ex.get("currency", "INR"),
            "Payment Terms": ex.get("payment_terms") or "Unspecified",
            "Lead Time": f"{ex.get('delivery_days')} days" if ex.get("delivery_days") else "Unspecified",
            "Freight Terms": ex.get("freight") or "Unspecified",
            "Taxes": ex.get("taxes") or "18% GST Extra",
            "Discounts & Conditions": ex.get("discounts") or "None stated",
            "Quotation Validity": ex.get("validity") or "30 days",
            "SKUs Quoted": f"{len(valid_items)} / 30 ({len(valid_items)/30*100:.0f}%)"
        })
    return pd.DataFrame(rows)


def build_technical_compliance_matrix(normalized_df):
    """
    Item-level technical compliance evaluation matrix.
    """
    if normalized_df.empty:
        return pd.DataFrame()

    cols = [
        "item_id", "description_rfx", "ply", "gsm", "dimensions",
        "vendor", "technical_compliance", "technical_deviation_notes", "evidence"
    ]
    avail_cols = [c for c in cols if c in normalized_df.columns]
    return normalized_df[avail_cols].sort_values(["item_id", "vendor"])


def calculate_basket_totals(normalized_df, catalog_df):
    """
    Calculate Total Quoted Spend, Extended Costs, and Common Comparable Basket Spend.
    """
    if normalized_df.empty:
        return pd.DataFrame()

    vendors = normalized_df["vendor"].unique()
    common_skus = set(catalog_df["item_id"])
    for v in vendors:
        v_skus = set(normalized_df[(normalized_df["vendor"] == v) & (normalized_df["normalized_price_native"].notna())]["item_id"])
        common_skus = common_skus.intersection(v_skus)

    summary_rows = []
    for v in vendors:
        v_df = normalized_df[normalized_df["vendor"] == v]
        quoted_count = v_df["normalized_price_native"].notna().sum()
        total_extended = v_df["extended_cost_native"].sum()

        common_df = v_df[v_df["item_id"].isin(common_skus)]
        common_basket_extended = common_df["extended_cost_native"].sum()
        avg_unit_price = v_df["normalized_price_native"].mean()

        currency = v_df["currency"].iloc[0] if not v_df.empty else "INR"

        summary_rows.append({
            "Vendor": v,
            "Currency": currency,
            "SKUs Quoted": int(quoted_count),
            "Coverage %": f"{quoted_count / 30 * 100:.1f}%",
            "Average Unit Price": round(avg_unit_price, 2) if pd.notna(avg_unit_price) else None,
            "Total Extended Spend": round(total_extended, 2) if pd.notna(total_extended) else None,
            f"Common Basket Spend ({len(common_skus)} SKUs)": round(common_basket_extended, 2) if pd.notna(common_basket_extended) else None,
            "Payment Terms": v_df["payment_terms"].iloc[0] if not v_df.empty else "",
            "Lead Time": f"{v_df['delivery_days'].iloc[0]} days" if not v_df.empty and pd.notna(v_df['delivery_days'].iloc[0]) else "N/A",
            "Freight": v_df["freight"].iloc[0] if not v_df.empty else ""
        })

    return pd.DataFrame(summary_rows)


def generate_cost_and_risk_summary(normalized_df, extractions, catalog_df):
    """
    Generate an executive cost and risk summary for procurement evaluation.
    """
    basket_df = calculate_basket_totals(normalized_df, catalog_df)
    risks = []
    highlights = []

    for ex in extractions:
        v = ex.get("vendor", "")
        items = ex.get("items", [])
        quoted_ids = {it.get("item_id") for it in items if it.get("quoted_price") is not None}
        missing = set(catalog_df["item_id"]) - quoted_ids
        if missing:
            risks.append(f"**{v}**: Incomplete catalog coverage — missing {len(missing)} SKUs ({', '.join(sorted(missing))}).")

        freight = (ex.get("freight") or "").lower()
        if "ex-works" in freight or "extra" in freight:
            risks.append(f"**{v}**: Freight risk — {ex.get('freight')}. Landed cost will be higher than quoted unit prices.")

        discounts = ex.get("discounts", "")
        if discounts and "5%" in discounts:
            highlights.append(f"**{v}**: Commercial incentive — {discounts}. (Requires buyer verification of total order value threshold).")

    # Find lowest cost vendor on common basket
    if not basket_df.empty and "Common Basket Spend (27 SKUs)" in basket_df.columns:
        sorted_common = basket_df.sort_values("Common Basket Spend (27 SKUs)")
        if not sorted_common.empty:
            best_v = sorted_common.iloc[0]["Vendor"]
            best_spend = sorted_common.iloc[0]["Common Basket Spend (27 SKUs)"]
            highlights.append(f"**Cost Leader (Common 27 SKUs)**: **{best_v}** offers the lowest comparable basket spend of ₹{best_spend:,.2f}.")

    return {
        "basket_summary": basket_df,
        "risks": risks,
        "highlights": highlights
    }
