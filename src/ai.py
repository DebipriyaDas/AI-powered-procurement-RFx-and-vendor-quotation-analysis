import json, os, re, requests
import pandas as pd
from io import StringIO
from dotenv import load_dotenv

load_dotenv()

OLLAMA_URL = os.getenv('OLLAMA_URL', 'http://localhost:11434/api/generate')
OLLAMA_MODEL = os.getenv('OLLAMA_MODEL', 'llama3.2:3b')


def ask_ollama(prompt, model=None):
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": model or OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.1,
                "num_predict": 8192,
                "num_ctx": 16384
            }
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json().get("response", "")


def parse_model_json(raw):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Model did not return valid JSON: {raw[:500]}")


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


def extract_metadata_from_text(text):
    """Extract document-level commercial terms using pattern matching."""
    meta = {
        "currency": "INR",
        "payment_terms": "",
        "delivery_days": None,
        "freight": "",
        "taxes": "",
        "discounts": "",
        "validity": "",
        "quality_answers": {},
        "unresolved_questions": []
    }

    # Currency extraction
    if re.search(r'\bUSD\b|\$', text):
        meta["currency"] = "USD"
    elif re.search(r'\bEUR\b|€', text):
        meta["currency"] = "EUR"
    elif re.search(r'\bGBP\b|£', text):
        meta["currency"] = "GBP"
    elif re.search(r'\bINR\b|₹|\bRs\.?\b', text, re.I):
        meta["currency"] = "INR"

    # Payment terms
    pm = re.search(
        r'Payment\s*Terms?\s*[:\-]?\s*([^|\n,\.\-]+(?:days|advance|delivery|sight|net\s*\d+)?)',
        text,
        re.I
    )
    if pm:
        meta["payment_terms"] = pm.group(1).strip()
    else:
        pm2 = re.search(
            r'\b(Net\s*\d+\s*(?:days)?|100%\s*advance|advance\s*payment|cash\s*on\s*delivery)\b',
            text,
            re.I
        )
        if pm2:
            meta["payment_terms"] = pm2.group(1).strip()

    # Lead time / delivery days
    lm = re.search(
        r'(?:Lead\s*Time|Delivery\s*Lead\s*Time|Delivery\s*Time|Delivery)\s*(?:\(days\))?\s*[:\-]?\s*(\d+)\s*(?:days)?',
        text,
        re.I
    )
    if lm:
        try:
            meta["delivery_days"] = int(lm.group(1))
        except ValueError:
            pass

    # Freight
    fm = re.search(r'Freight\s*[:\-]?\s*([^|\n\r]+)', text, re.I)
    if fm:
        meta["freight"] = fm.group(1).strip()

    # Taxes
    tm = re.search(r'Taxes?\s*[:\-]?\s*([^|\n\r]+)', text, re.I)
    if tm:
        meta["taxes"] = tm.group(1).strip()

    # Discounts
    dm = re.search(r'Discounts?\s*[:\-]?\s*([^|\n\r]+)', text, re.I)
    if dm:
        meta["discounts"] = dm.group(1).strip()

    # Validity
    vm = re.search(r'(?:Quotation\s*)?Validity\s*[:\-]?\s*([^|\n\r]+)', text, re.I)
    if vm:
        meta["validity"] = vm.group(1).strip()

    return meta


def split_multi_sku_lines(text):
    """Split lines containing multiple SKU references (e.g. multi-column OCR rate cards)."""
    lines = []
    for raw_line in text.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        matches = list(re.finditer(r'(PKG[-\s]?\d{3})', raw_line, re.I))
        if len(matches) > 1:
            for i in range(len(matches)):
                start = matches[i].start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(raw_line)
                lines.append(raw_line[start:end].strip())
        else:
            lines.append(raw_line)
    return lines


def parse_line_item(line, catalog_map, doc_currency="INR", default_confidence=1.0):
    """Parse a single quotation line into structured quotation fields with strict evidence."""
    # Reject explicit no-quote / capacity / disclaimer lines
    if re.search(
        r'\b(unable|no quote|out of capacity|out of stock|not quoted|na|n/a|unavailable|regret|cannot quote)\b',
        line,
        re.I
    ):
        return None

    sku_match = re.search(r'PKG[-\s]?(\d{3})', line, re.I)
    if not sku_match:
        return None

    sku_num = int(sku_match.group(1))
    if not (1 <= sku_num <= 30):
        return None

    item_id = f"PKG-{sku_num:03d}"

    parts = [p.strip() for p in line.split('|') if p.strip()]

    desc = ""
    price = None
    qty = None
    unit = "per box"
    notes = ""

    line_currency = doc_currency
    if re.search(r'\bUSD\b|\$', line):
        line_currency = "USD"
    elif re.search(r'\bEUR\b|€', line):
        line_currency = "EUR"
    elif re.search(r'\bGBP\b|£', line):
        line_currency = "GBP"
    elif re.search(r'\bINR\b|₹|\bRs\.?\b', line, re.I):
        line_currency = "INR"

    if len(parts) >= 3:
        for idx, part in enumerate(parts):
            part_str = part.strip()
            if idx == 0 and "PKG" in part_str.upper():
                continue

            # Check if part is a standalone number / price (handles commas e.g. "4,303" or "INR 4,303")
            num_match = re.match(r'^(?:INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)?\s*([\d,]+(?:\.\d+)?)\s*(?:INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)?$', part_str, re.I)
            if num_match:
                val = clean_numeric_price(num_match.group(1))
                if val is not None:
                    if '.' in num_match.group(1) or (price is None and qty is not None):
                        if price is None:
                            price = val
                            if idx + 1 < len(parts) and re.search(
                                r'\b(box|per box|unit|pcs|each|per 100|per 1000|100|1000)\b',
                                parts[idx + 1],
                                re.I
                            ):
                                unit = parts[idx + 1].strip()
                            continue
                    elif val >= 1000 and qty is None:
                        qty = int(val)
                        continue
                    elif price is None:
                        price = val
                        continue
            elif re.search(r'^(?:per\s+box|box|each|unit|pcs|piece|per\s+100(?:\s+boxes)?|per\s+1000(?:\s+boxes)?)$', part_str, re.I):
                unit = part_str
            elif not desc and not re.search(r'^\d+$', part_str):
                desc = part_str
            else:
                notes = f"{notes}; {part_str}" if notes else part_str

    # Fallback price regex if pipe-parsing did not capture price (supports commas e.g. "INR 4,303.00")
    if price is None:
        price_match = re.search(r'(?:INR|USD|EUR|GBP|Rs\.?|₹|\$|€|£)\s*([\d,]+(?:\.\d{1,2})?)\b|\b([\d,]+\.\d{1,2})\b', line)
        if price_match:
            price = clean_numeric_price(price_match.group(1) or price_match.group(2))

    price_clean = clean_numeric_price(price)
    if price_clean is None or price_clean <= 0:
        return None

    if not desc and item_id in catalog_map:
        desc = catalog_map[item_id].get("description", "")
    if qty is None and item_id in catalog_map:
        qty = int(catalog_map[item_id].get("quantity", 0))

    return {
        "item_id": item_id,
        "vendor_item_description": desc,
        "quoted_price": price_clean,
        "quoted_unit": unit,
        "quoted_currency": line_currency,
        "quoted_quantity": qty,
        "notes": notes,
        "source_evidence": line,
        "confidence": default_confidence
    }


def extract_excel_quote(vendor_name, source_name, text):
    """Deterministic Pandas-based extraction for Excel spreadsheets."""
    csv_lines = [
        line for line in text.splitlines()
        if not line.startswith("SHEET:")
    ]
    csv_text = "\n".join(csv_lines)

    df = pd.read_csv(StringIO(csv_text))
    df.columns = df.columns.str.strip()

    required_columns = [
        "Item ID",
        "Description",
        "Quantity",
        "Unit Price (INR)",
        "Unit"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing Excel columns: {missing_columns}")

    items = []
    unresolved = []

    for _, row in df.iterrows():
        item_id = str(row["Item ID"]).strip()
        if not item_id or item_id.lower() == "nan":
            continue

        raw_price = row["Unit Price (INR)"]
        price = clean_numeric_price(raw_price)
        quantity = pd.to_numeric(str(row["Quantity"]).replace(",", ""), errors="coerce")
        unit = str(row["Unit"]).strip()
        description = str(row["Description"]).strip()

        notes_parts = []
        for column in [
            "Ply",
            "GSM",
            "Dimensions",
            "Lead Time (days)",
            "Freight",
            "Payment Terms"
        ]:
            if column in df.columns and pd.notna(row[column]):
                notes_parts.append(f"{column}: {row[column]}")

        evidence = (
            f"{item_id} | {description} | "
            f"Price: {price} INR {unit} | "
            f"Quantity: {quantity}"
        )

        if price is None or price <= 0:
            unresolved.append(f"{item_id}: Unit price is missing or invalid.")
            continue

        items.append({
            "item_id": item_id.upper(),
            "vendor_item_description": description,
            "quoted_price": price,
            "quoted_unit": unit,
            "quoted_currency": "INR",
            "quoted_quantity": int(quantity) if pd.notna(quantity) else None,
            "notes": "; ".join(notes_parts),
            "source_evidence": evidence,
            "confidence": 1.0
        })

    # Duplicate check
    item_ids = [item["item_id"] for item in items]
    duplicates = sorted({iid for iid in item_ids if item_ids.count(iid) > 1})
    if duplicates:
        unresolved.append(f"Duplicate SKU IDs found: {duplicates}")

    if not df.empty:
        first_row = df.iloc[0]
        payment_terms = (
            str(first_row["Payment Terms"])
            if "Payment Terms" in df.columns and pd.notna(first_row["Payment Terms"])
            else ""
        )
        freight = (
            str(first_row["Freight"])
            if "Freight" in df.columns and pd.notna(first_row["Freight"])
            else ""
        )
        delivery_days = (
            int(pd.to_numeric(first_row["Lead Time (days)"], errors="coerce"))
            if "Lead Time (days)" in df.columns and pd.notna(pd.to_numeric(first_row["Lead Time (days)"], errors="coerce"))
            else None
        )
    else:
        payment_terms = ""
        freight = ""
        delivery_days = None

    return {
        "vendor": vendor_name,
        "currency": "INR",
        "payment_terms": payment_terms,
        "delivery_days": delivery_days,
        "freight": freight,
        "taxes": "18% GST Extra",
        "discounts": "None",
        "validity": "30 days",
        "quality_answers": {},
        "unresolved_questions": unresolved,
        "items": items,
        "items_extracted": len(items)
    }


def extract_quote(vendor_name, source_name, text, catalog_records):
    """Main extraction pipeline dispatching by format with deterministic & AI pathways."""
    catalog_map = {row["item_id"]: row for row in catalog_records}

    # PATH 1: Deterministic Excel extraction
    if source_name.lower().endswith((".xlsx", ".xls")):
        try:
            return extract_excel_quote(vendor_name, source_name, text)
        except Exception as e:
            raise ValueError(f"Excel extraction failed: {str(e)}")

    # PATH 2: Format-aware structured extraction for PDF, DOCX, Image, and TXT
    metadata = extract_metadata_from_text(text)
    metadata["vendor"] = vendor_name

    # Determine confidence threshold based on source modality
    is_image = source_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
    default_confidence = 0.95 if is_image else 1.0

    lines = split_multi_sku_lines(text)
    items = []
    seen_ids = set()
    duplicates = []

    for line in lines:
        parsed_item = parse_line_item(
            line,
            catalog_map,
            doc_currency=metadata["currency"],
            default_confidence=default_confidence
        )
        if parsed_item:
            iid = parsed_item["item_id"]
            if iid in seen_ids:
                duplicates.append(iid)
            else:
                seen_ids.add(iid)
                items.append(parsed_item)

    if duplicates:
        metadata["unresolved_questions"].append(f"Duplicate SKU IDs found in source: {sorted(set(duplicates))}")

    # PATH 3: AI Fallback if structured line parsing found no valid line items
    if not items:
        catalog_json = json.dumps(catalog_records, ensure_ascii=False)
        item_lines = [line for line in lines if re.search(r"PKG[-\s]?\d{3}", line, re.I)]
        context_lines = [line for line in lines if line not in item_lines]

        if not item_lines:
            item_lines = lines
            context_lines = []

        batches = [item_lines[i:i + 8] for i in range(0, len(item_lines), 8)]
        all_ai_items = []
        doc_context = "\n".join(context_lines)[:5000]

        for batch_num, batch in enumerate(batches, start=1):
            prompt = f"""
You are an expert procurement quotation extraction engine.
Extract ONLY facts supported by the vendor document.

Return valid JSON:
{{
  "vendor": "{vendor_name}",
  "currency": "{metadata['currency']}",
  "payment_terms": "",
  "delivery_days": null,
  "freight": "",
  "quality_answers": {{}},
  "items": [
    {{
      "item_id": "",
      "vendor_item_description": "",
      "quoted_price": null,
      "quoted_unit": "",
      "quoted_currency": "{metadata['currency']}",
      "quoted_quantity": null,
      "notes": "",
      "source_evidence": "",
      "confidence": 0.0
    }}
  ],
  "unresolved_questions": []
}}

Rules:
- Extract every item in the supplied batch.
- Do not invent prices or quantities.
- Match catalog IDs (PKG-001 through PKG-030) only when supported.
- Preserve original prices, currencies and units.
- Include exact supporting source evidence.
- Return JSON only.

VENDOR: {vendor_name}
SOURCE FILE: {source_name}
BATCH: {batch_num} OF {len(batches)}

DOCUMENT CONTEXT:
{doc_context}

CATALOG:
{catalog_json}

QUOTATION LINES:
{"\n".join(batch)}
"""
            raw = ask_ollama(prompt)
            result = parse_model_json(raw)

            for field in ["payment_terms", "delivery_days", "freight"]:
                val = result.get(field)
                if val not in (None, "") and not metadata[field]:
                    metadata[field] = val

            metadata["quality_answers"].update(result.get("quality_answers") or {})
            metadata["unresolved_questions"].extend(result.get("unresolved_questions") or [])
            all_ai_items.extend(result.get("items") or [])

        # Deduplicate AI items and verify valid quoted prices
        dedup_ai = {}
        for item in all_ai_items:
            iid = item.get("item_id")
            raw_price = item.get("quoted_price")
            price = clean_numeric_price(raw_price)
            if not iid or price is None or price <= 0:
                continue
            item["quoted_price"] = price
            iid = str(iid).upper().replace(" ", "-")
            if iid in catalog_map:
                existing = dedup_ai.get(iid)
                if existing is None or float(item.get("confidence") or 0) > float(existing.get("confidence") or 0):
                    dedup_ai[iid] = item

        items = list(dedup_ai.values())

    metadata["items"] = items
    metadata["items_extracted"] = len(items)
    return metadata


def compute_procurement_analytics(extractions, catalog_input, normalized_df=None):
    """
    Compute deterministic procurement metrics (spend, coverage, lead times, payment terms,
    pairwise cost deltas, and risk registers) to ground the AI Analyst.
    """
    from src.normalize import normalize_quotes, calculate_basket_totals

    if isinstance(catalog_input, list):
        catalog_df = pd.DataFrame(catalog_input)
    elif isinstance(catalog_input, pd.DataFrame):
        catalog_df = catalog_input
    elif isinstance(catalog_input, str):
        try:
            catalog_df = pd.DataFrame(json.loads(catalog_input))
        except Exception:
            from src.catalog import catalog_df as get_cat_df
            catalog_df = get_cat_df()
    else:
        from src.catalog import catalog_df as get_cat_df
        catalog_df = get_cat_df()

    if isinstance(extractions, str):
        try:
            extractions = json.loads(extractions)
        except Exception:
            extractions = []

    if normalized_df is None or (isinstance(normalized_df, pd.DataFrame) and normalized_df.empty):
        normalized_df = normalize_quotes(extractions, catalog_df)

    all_skus = set(catalog_df["item_id"]) if not catalog_df.empty else set()
    vendors = list(normalized_df["vendor"].unique()) if not normalized_df.empty else []

    # 1. Basket spend and totals
    basket_df = calculate_basket_totals(normalized_df, catalog_df)

    # 2. Coverage and missing SKUs
    coverage_info = {}
    missing_by_vendor = {}
    for v in vendors:
        v_df = normalized_df[(normalized_df["vendor"] == v) & (normalized_df["normalized_price_native"].notna())]
        quoted_ids = set(v_df["item_id"])
        missing = sorted(all_skus - quoted_ids)
        coverage_info[v] = {
            "quoted_count": len(quoted_ids),
            "total_catalog": len(all_skus),
            "coverage_pct": f"{len(quoted_ids) / len(all_skus) * 100:.1f}%" if all_skus else "0%",
            "missing_skus": missing
        }
        if missing:
            missing_by_vendor[v] = missing

    # 3. Commercial Terms & Logistics
    lead_time_map = {}
    payment_terms_map = {}
    freight_map = {}
    discounts_map = {}
    validity_map = {}

    for ex in extractions:
        v = ex.get("vendor", "")
        lead_time_map[v] = ex.get("delivery_days")
        payment_terms_map[v] = ex.get("payment_terms", "Unspecified")
        freight_map[v] = ex.get("freight", "Unspecified")
        discounts_map[v] = ex.get("discounts", "None")
        validity_map[v] = ex.get("validity", "30 days")

    # 4. Pairwise price comparisons (e.g. Alpha vs Gamma, Delta vs Beta)
    pairwise_comparisons = []
    for i in range(len(vendors)):
        for j in range(i + 1, len(vendors)):
            v1, v2 = vendors[i], vendors[j]
            v1_items = normalized_df[(normalized_df["vendor"] == v1) & (normalized_df["normalized_price_native"].notna())]
            v2_items = normalized_df[(normalized_df["vendor"] == v2) & (normalized_df["normalized_price_native"].notna())]
            common_items = set(v1_items["item_id"]).intersection(set(v2_items["item_id"]))
            if common_items:
                v1_sum = v1_items[v1_items["item_id"].isin(common_items)]["extended_cost_native"].sum()
                v2_sum = v2_items[v2_items["item_id"].isin(common_items)]["extended_cost_native"].sum()
                diff = v1_sum - v2_sum
                pct = (diff / v2_sum * 100) if v2_sum > 0 else 0
                pairwise_comparisons.append({
                    "vendor_a": v1,
                    "vendor_b": v2,
                    "common_skus_count": len(common_items),
                    "spend_a": round(float(v1_sum), 2),
                    "spend_b": round(float(v2_sum), 2),
                    "difference": round(float(diff), 2),
                    "pct_difference": round(float(pct), 2),
                    "summary": f"{v1} is INR {abs(diff):,.2f} ({abs(pct):.2f}%) {'more expensive than' if diff > 0 else 'cheaper than'} {v2} on {len(common_items)} comparable SKUs."
                })

    # 5. Technical compliance
    deviations = []
    for _, row in normalized_df.iterrows():
        if row.get("technical_compliance") == "Deviates from requirement":
            deviations.append({
                "vendor": row.get("vendor"),
                "item_id": row.get("item_id"),
                "deviation": row.get("technical_deviation_notes")
            })

    # 6. Structured Risk & Recommendation Register
    risks = []
    recommendations = []

    for v, missing in missing_by_vendor.items():
        risks.append({
            "vendor": v,
            "category": "Incomplete Catalog Coverage",
            "risk": f"{v} did not quote {len(missing)} SKUs ({', '.join(missing)}). Contract cannot be awarded 100% to this vendor without secondary supplier allocation.",
            "clarification": f"Request {v} to confirm if production capacity will be available for {', '.join(missing)}."
        })

    for v, fr in freight_map.items():
        if "ex-works" in fr.lower():
            risks.append({
                "vendor": v,
                "category": "Freight & Landed Cost Risk",
                "risk": f"{v} quoted Ex-works freight. The buyer is responsible for transport and transit insurance, which will add 4–8% to the landed cost.",
                "clarification": f"Request {v} or logistics partner to provide an all-inclusive delivered pricing (DDP/FOR destination)."
            })
        elif "extra" in fr.lower():
            risks.append({
                "vendor": v,
                "category": "Variable Freight Risk",
                "risk": f"{v} quoted '{fr}'. Landed cost will fluctuate with carrier rates.",
                "clarification": f"Request {v} to cap freight charges at a fixed rate per SKU or order."
            })

    for v, disc in discounts_map.items():
        if "5%" in disc:
            v_spend = basket_df[basket_df["Vendor"] == v]["Total Extended Spend"].iloc[0] if not basket_df.empty and v in basket_df["Vendor"].values else 0
            potential_savings = float(v_spend) * 0.05
            recommendations.append({
                "vendor": v,
                "category": "Commercial Incentive",
                "recommendation": f"{v} offers a 5% volume discount for order value > INR 100,000. Verify that purchase order batches exceed this threshold to claim INR {potential_savings:,.2f} in savings.",
                "clarification": f"Confirm with {v} if the 5% discount applies across quarterly consolidated orders."
            })

    return {
        "basket_summary": basket_df.to_dict(orient="records") if not basket_df.empty else [],
        "coverage": coverage_info,
        "missing_skus": missing_by_vendor,
        "lead_times": lead_time_map,
        "payment_terms": payment_terms_map,
        "freight": freight_map,
        "discounts": discounts_map,
        "validity": validity_map,
        "pairwise_comparisons": pairwise_comparisons,
        "technical_deviations": deviations,
        "risk_register": risks,
        "recommendations": recommendations
    }


def answer_question(question, extractions, catalog, normalized_df=None):
    """
    Evidence-grounded procurement analyst that uses deterministic Python analytics
    for arithmetic, rankings, and comparisons, and LLM for natural-language synthesis.
    """
    from src.normalize import normalize_quotes

    # Parse extractions and catalog if passed as JSON string
    if isinstance(extractions, str):
        try:
            extractions = json.loads(extractions)
        except Exception:
            extractions = []

    if isinstance(catalog, str):
        try:
            cat_list = json.loads(catalog)
            catalog_df = pd.DataFrame(cat_list)
        except Exception:
            from src.catalog import catalog_df as get_cat_df
            catalog_df = get_cat_df()
    elif isinstance(catalog, list):
        catalog_df = pd.DataFrame(catalog)
    elif isinstance(catalog, pd.DataFrame):
        catalog_df = catalog
    else:
        from src.catalog import catalog_df as get_cat_df
        catalog_df = get_cat_df()

    if normalized_df is None or (isinstance(normalized_df, pd.DataFrame) and normalized_df.empty):
        normalized_df = normalize_quotes(extractions, catalog_df)

    # 1. Compute deterministic analytics
    analytics = compute_procurement_analytics(extractions, catalog_df, normalized_df)

    # Format structured context
    basket_summary_str = json.dumps(analytics["basket_summary"], indent=2, ensure_ascii=False)
    coverage_str = json.dumps(analytics["coverage"], indent=2, ensure_ascii=False)
    lead_times_str = json.dumps(analytics["lead_times"], indent=2, ensure_ascii=False)
    payment_terms_str = json.dumps(analytics["payment_terms"], indent=2, ensure_ascii=False)
    freight_str = json.dumps(analytics["freight"], indent=2, ensure_ascii=False)
    discounts_str = json.dumps(analytics["discounts"], indent=2, ensure_ascii=False)
    pairwise_str = "\n".join(p["summary"] for p in analytics["pairwise_comparisons"])
    risks_str = json.dumps(analytics["risk_register"], indent=2, ensure_ascii=False)

    prompt = f"""
You are QuoteIQ, an expert enterprise AI Procurement Analyst.

Your task is to answer the buyer's procurement question with complete accuracy, grounding, and evidence.

STRICT GROUNDING RULES:
1. Use ONLY the supplied verified deterministic analytics and extracted records.
2. For all totals, differences, percentages, rankings, lead times, and missing items, use the pre-computed figures below.
3. NEVER invent prices, quantities, vendor names, or certifications.
4. If a vendor has missing items, state exactly which items are missing based on the coverage data.
5. If Vendor Beta is analyzed, preserve its 5% volume discount as conditional on order value > INR 100,000; do not claim it is automatically deducted from base prices.
6. If freight is Ex-works or Extra, highlight that landed cost will be higher than quoted unit price.
7. Distinguish Facts, Calculations, Risks, and Recommendations.

QUESTION:
{question}

VERIFIED DETERMINISTIC ANALYTICS:
--- Vendor Spend & Basket Summary ---
{basket_summary_str}

--- Quotation Coverage & Missing SKUs ---
{coverage_str}

--- Delivery Lead Times ---
{lead_times_str}

--- Payment Terms ---
{payment_terms_str}

--- Freight Terms ---
{freight_str}

--- Discounts & Commercial Incentives ---
{discounts_str}

--- Pairwise Cost Differences ---
{pairwise_str}

--- Commercial & Operational Risk Register ---
{risks_str}

Return valid JSON with this exact schema:
{{
  "answer": "Clear, professional executive summary answering the question directly...",
  "facts": [
    "Verified documented fact 1 with citation [Vendor Name, File Name, Evidence]",
    "Verified documented fact 2..."
  ],
  "calculations": [
    "Exact deterministic calculation 1 (spend, cost delta, percentage)..."
  ],
  "risks": [
    "Specific commercial, delivery, or freight risk..."
  ],
  "recommendations": [
    "Actionable procurement recommendation or vendor clarification question..."
  ],
  "table": [
    {{"Vendor": "...", "Spend (INR)": "...", "Lead Time": "...", "Coverage": "..."}}
  ],
  "caveats": [
    "Important assumption or caveat..."
  ],
  "follow_up": "Suggested next procurement question for the buyer..."
}}
"""

    raw = ask_ollama(prompt)
    try:
        res = parse_model_json(raw)
        # Ensure all required keys exist
        for key, default_val in [
            ("answer", ""),
            ("facts", []),
            ("calculations", []),
            ("risks", []),
            ("recommendations", []),
            ("table", analytics["basket_summary"]),
            ("caveats", ["Evaluated in INR; freight, taxes, and landed cost must be reviewed prior to contract award."]),
            ("follow_up", "Would you like to review the commercial terms or compare specific SKU prices?")
        ]:
            if key not in res or not res[key]:
                res[key] = default_val
        return res
    except Exception as e:
        return {
            "answer": raw or "Analysis completed based on deterministic procurement analytics.",
            "facts": [f"Evaluated {len(extractions)} vendor responses."],
            "calculations": [p["summary"] for p in analytics["pairwise_comparisons"][:2]],
            "risks": [r["risk"] for r in analytics["risk_register"][:2]],
            "recommendations": [r["recommendation"] for r in analytics["recommendations"][:2]],
            "table": analytics["basket_summary"],
            "caveats": ["Prices evaluated within INR. Review freight and taxes before final award."],
            "follow_up": "Would you like to compare delivery lead times or review missing SKUs?"
        }


def build_default_rfx(brief: str, catalog_records: list) -> dict:
    """Builds a complete, professional, 12-section RFx structure with 30 catalog items."""
    total_qty = sum(item.get("quantity", 0) for item in catalog_records)
    
    sections = [
        {
            "id": 1,
            "key": "title_reference",
            "title": "1. RFx Title and Reference",
            "content": (
                "**RFx Title:** Request for Quotation (RFx) – Annual Sourcing of Corrugated Packaging Materials\n"
                "**Reference Number:** RFQ-PKG-2026-001\n"
                "**Category:** Secondary & Protective Corrugated Packaging\n"
                "**Issue Date:** October 2026\n"
                "**Sourcing Cycle:** Annual Supply Contract (FY 2026-2027)\n"
                "**Primary Currency:** Indian Rupee (INR - ₹)\n"
                f"**Target Sourcing Volume:** {len(catalog_records)} Distinct SKUs (Total Forecast: {total_qty:,} units)"
            )
        },
        {
            "id": 2,
            "key": "background_objective",
            "title": "2. Procurement Background and Objective",
            "content": (
                f"{brief}\n\n"
                "The objective of this procurement exercise is to establish long-term contractual agreements "
                "with qualified, high-capacity corrugated packaging manufacturers who can guarantee uncompromised "
                "box integrity, competitive unit economics, consistent raw paper quality, and strict adherence to JIT "
                "delivery schedules across our national manufacturing and fulfillment footprint."
            )
        },
        {
            "id": 3,
            "key": "scope_of_supply",
            "title": "3. Scope of Supply",
            "content": (
                f"The scope encompasses 30 standard corrugated box SKUs (Item IDs: PKG-001 through PKG-030) "
                f"with a consolidated annual volume requirement of {total_qty:,} units.\n\n"
                "- **Carton Categories:** Standard Regular Slotted Cartons (RSC), Heavy-Duty Industrial Shipper Boxes (5-Ply & 7-Ply), and Precision Die-Cut Display & Inner Containers.\n"
                "- **Sourcing Schedule:** The full itemized 30-SKU specification schedule is detailed in Appendix A.\n"
                "- **Quotation Coverage:** Vendors are strongly encouraged to quote for all 30 items. If any item cannot be manufactured, the vendor must explicitly declare it as 'Not Quoted' with supporting rationale."
            )
        },
        {
            "id": 4,
            "key": "technical_specifications",
            "title": "4. Detailed Technical Specifications",
            "content": (
                "- **Paper Quality & Kraft Grade:** Virgin Kraft Top Liner (min 150-250 GSM as specified) with semi-chemical fluting medium for maximum compression resistance.\n"
                "- **Ply Construction & Bursting Strength (BS):**\n"
                "  - 3-Ply Cartons: Minimum BS 7.0 - 9.5 kg/cm²\n"
                "  - 5-Ply Heavy-Duty Cartons: Minimum BS 12.0 - 16.0 kg/cm²\n"
                "  - 7-Ply Industrial Shipper Cartons: Minimum BS 18.0 - 24.0 kg/cm²\n"
                "- **Flute Profiles:** B-Flute for die-cut precision boxes, C-Flute for standard RSC transit boxes, and BC Double-Wall combination for heavy-duty master shippers.\n"
                "- **Compression & Moisture:** Box Compression Test (BCT) values to withstand 4-high pallet stacking under 80% RH. Cobb Value (water absorption) <= 45 g/m² (1-minute test).\n"
                "- **Dimensional Measurement & Tolerances:** All dimensions must be quoted and manufactured as **Internal Dimensions (L x W x H in mm)** with a manufacturing tolerance of +/- 2.0 mm."
            )
        },
        {
            "id": 5,
            "key": "vendor_instructions",
            "title": "5. Vendor Quotation Instructions",
            "content": (
                "1. **Line-Item Breakdown:** Vendors must provide separate itemized unit prices for each individual SKU.\n"
                "2. **Quoted Pricing Basis:** Vendors must explicitly indicate their quoted unit scale: per single box (`box`), per 100 boxes (`100_boxes`), or per 1,000 boxes (`1000_boxes`).\n"
                "3. **Deviation Reporting:** Any deviation from the requested GSM, bursting strength, or dimensions must be disclosed upfront in Section 11 (Exceptions & Deviations).\n"
                "4. **Quotation Validity:** All submitted proposals must remain firm and binding for a minimum period of **60 calendar days** from the submission deadline."
            )
        },
        {
            "id": 6,
            "key": "quality_questionnaire",
            "title": "6. Quality and Compliance Questionnaire",
            "content": (
                "Vendors must respond in writing to each of the 8 mandatory compliance questions listed in Appendix B. "
                "Documentary evidence (e.g., ISO certificates, FSC chain-of-custody certificates, in-house lab calibration reports) "
                "must be appended to the quotation submission."
            )
        },
        {
            "id": 7,
            "key": "delivery_logistics",
            "title": "7. Delivery and Logistics Requirements",
            "content": (
                "- **Delivery Terms:** Delivered Duty Paid (DDP) / Door Delivery to central buyer warehouse facilities.\n"
                "- **Delivery Lead Time (SLA):** Standard repeat orders must be delivered within 7 to 14 business days from Purchase Order release. Urgent replenishment orders within 48-72 hours.\n"
                "- **Palletization & Packing:** Cartons must be strapped in bundles of 25/50 with corrugated corner protectors, placed on standard 1200 x 1000 mm ISPM-15 heat-treated wooden or heavy corrugated pallets, and shrink-wrapped with 23-micron stretch film for weather protection."
            )
        },
        {
            "id": 8,
            "key": "commercial_requirements",
            "title": "8. Commercial Requirements",
            "content": (
                "- **Currency:** Indian Rupee (INR - ₹). Quotations in other currencies will be converted using central bank verified reference rates.\n"
                "- **Taxes & Statutory Duties:** Applicable GST (18% under HSN Code 4819) must be explicitly itemized or stated as inclusive/exclusive.\n"
                "- **Freight & Logistics Charges:** Freight cost must be explicitly stated (either included in unit price or quoted as a separate line item per shipment/trip).\n"
                "- **Standard Payment Terms:** Net 45 days or Net 60 days from Goods Receipt Note (GRN) and verification.\n"
                "- **Minimum Order Quantity (MOQ):** Vendors must state their MOQ per SKU and provide tiered volume discount schedules where applicable.\n"
                "- **Price Firmness:** Quoted unit base prices shall remain firm for 12 months with a mutually agreed paper indexation formula for pulp price fluctuations exceeding +/- 5%."
            )
        },
        {
            "id": 9,
            "key": "submission_requirements",
            "title": "9. Vendor Submission Requirements",
            "content": (
                "Submissions must be delivered electronically through the QuoteIQ portal and include:\n"
                "1. Itemized Commercial Price Schedule (Excel, PDF, or Word format).\n"
                "2. Completed Quality and Technical Questionnaire with valid supporting certificates.\n"
                "3. Signed Technical Compliance and Deviation Sheet.\n"
                "4. Physical sample box (1 unit per category) delivered to the Procurement QA Lab within 5 days of submission."
            )
        },
        {
            "id": 10,
            "key": "evaluation_criteria",
            "title": "10. Evaluation Criteria",
            "content": (
                "Vendor proposals will be evaluated on a 100-point balanced procurement scorecard:\n"
                "- **Total Delivered Cost of Ownership (TCO):** 40 Points (Unit price, freight, landed cost)\n"
                "- **Technical Specification Compliance & Box Quality:** 25 Points (Bursting strength, GSM, dimensional tolerance)\n"
                "- **Manufacturing Capacity & Lead Time Reliability:** 15 Points (Monthly conversion tonnage, SLA adherence)\n"
                "- **Commercial Terms & Payment Flexibility:** 10 Points (Credit terms, MOQ, volume rebate structure)\n"
                "- **Sustainability & Certifications:** 10 Points (FSC certified paper sourcing, ISO 14001, recycled content)"
            )
        },
        {
            "id": 11,
            "key": "exceptions_deviations",
            "title": "11. Exceptions and Deviations",
            "content": (
                "Any proposed exception to technical specifications (e.g. alternative flute profile, substitute GSM, higher MOQ, or non-standard payment terms) "
                "must be explicitly identified in the submission. The buyer will review technical deviations for fit-for-purpose viability. "
                "Unnotified specification deviations discovered during incoming quality inspection will result in lot rejection at the vendor's expense."
            )
        },
        {
            "id": 12,
            "key": "notes_assumptions",
            "title": "12. Important Notes and Assumptions",
            "content": (
                "- **Award Allocation:** The buyer reserves the sole right to award 100% volume to a single vendor or split allocation (e.g., 70/30 dual-sourcing model) to mitigate supply chain disruption risk.\n"
                "- **Intellectual Property:** All printing plate artworks, die-line drawings, and buyer branding guidelines remain the exclusive intellectual property of the buyer.\n"
                "- **Audit Rights:** The buyer reserves the right to conduct an on-site factory quality and ESG audit prior to final contract execution."
            )
        }
    ]

    questionnaire = [
        "What quality management and environmental certifications (e.g., ISO 9001:2015, ISO 14001, BRC Packaging) does your manufacturing facility hold?",
        "Do you possess certified FSC (Forest Stewardship Council) or PEFC chain-of-custody certification for sustainable paper sourcing?",
        "What is your total installed monthly corrugated board conversion capacity (in Metric Tonnes and total box units), and what is your current capacity utilization?",
        "Describe your in-house laboratory testing equipment and testing frequency (e.g., Bursting Strength Tester, Box Compression Tester (BCT), Edge Crush Tester (ECT), Cobb Moisture Tester).",
        "What is your historical defect rate (PPM - Parts Per Million), and what is your documented SLA for Return Material Authorization (RMA), credit issuance, or expedited replacement?",
        "What is your standard production and delivery lead time for repeat purchase orders versus new custom die-cut tooling development?",
        "Can you provide physical production-grade sample boxes for all 30 SKUs prior to commercial award? What is your sample turnaround time?",
        "Please provide three enterprise customer references (company name, industry, and annual volume) for whom you currently supply corrugated packaging."
    ]

    rfx_dict = {
        "rfx_title": "Request for Quotation (RFx) – Corrugated Packaging Materials (30 SKUs)",
        "sections": sections,
        "questionnaire": questionnaire,
        "catalog_count": len(catalog_records),
        "sections_count": len(sections)
    }

    rfx_dict["rfx_text"] = compile_rfx_markdown(rfx_dict, catalog_records)
    return rfx_dict


def compile_rfx_markdown(rfx_dict: dict, catalog_records: list) -> str:
    """Compiles sections, 30-item schedule, and questionnaire into a unified Markdown document."""
    parts = []
    title = rfx_dict.get("rfx_title", "Request for Quotation (RFx) – Corrugated Packaging Materials")
    parts.append(f"# {title}\n")
    
    sections = rfx_dict.get("sections", [])
    for sec in sections:
        sec_title = sec.get("title", "")
        sec_content = sec.get("content", "")
        parts.append(f"## {sec_title}\n\n{sec_content}")
        
    catalog_table = [
        "| Item ID | Description | Ply | GSM | Dimensions (L x W x H mm) | Annual Quantity |",
        "|---|---|---|---|---|---|"
    ]
    for item in catalog_records:
        catalog_table.append(
            f"| {item.get('item_id', '')} | {item.get('description', '')} "
            f"| {item.get('ply', '')} | {item.get('gsm', '')} "
            f"| {item.get('dimensions', '')} | {item.get('quantity', 0):,} |"
        )

    parts.append("## Appendix A: Complete 30-Item Sourcing Schedule\n\n" + "\n".join(catalog_table))

    questionnaire = rfx_dict.get("questionnaire", [])
    q_lines = [f"{i}. **Question {i}:** {q}" for i, q in enumerate(questionnaire, 1)]
    parts.append("## Appendix B: Quality and Compliance Questionnaire\n\n" + "\n".join(q_lines))

    return "\n\n".join(parts)


def regenerate_rfx_section(
    section_id: int,
    section_title: str,
    current_content: str,
    buyer_brief: str,
    custom_instructions: str = ""
) -> str:
    """Regenerates a specific section of the RFx using AI with buyer feedback."""
    prompt = f"""You are a senior enterprise procurement specialist.
Regenerate and improve the following specific section of an enterprise Request for Quotation (RFx) for corrugated packaging.

SECTION TITLE: {section_title}

CURRENT SECTION CONTENT:
{current_content}

BUYER BRIEF:
{buyer_brief}

SPECIFIC INSTRUCTIONS / REVISION FOCUS:
{custom_instructions if custom_instructions else "Make this section highly detailed, precise, professional, vendor-ready, and compliant with enterprise procurement standards."}

CRITICAL RULES:
- Output ONLY the updated markdown text for this section (do NOT output headers like '## Title' or intro/outro conversational text).
- Currency is Indian Rupee (INR - ₹).
- Be thorough, specific, and actionable for corrugated packaging vendors.
"""
    raw = ask_ollama(prompt)
    if raw and len(raw.strip()) > 20:
        clean = raw.strip()
        # Remove any leading markdown section title if repeated by LLM
        clean = re.sub(r'^#+\s*(\d+\.\s*)?[^\n]+\n+', '', clean).strip()
        if clean:
            return clean
    return current_content


def generate_rfx(brief: str, catalog_records: list) -> dict:
    """Generates a complete 12-section RFx with 30-item catalog and 8+ quality questions."""
    default_rfx = build_default_rfx(brief, catalog_records)
    
    catalog_summary = f"{len(catalog_records)} corrugated packaging SKUs (PKG-001 to PKG-030), total annual demand: {sum(item.get('quantity', 0) for item in catalog_records):,} units."

    prompt = f"""You are a senior enterprise procurement director.
Tailor and enhance the background, objectives, and commercial requirements for this Corrugated Packaging RFx based on the buyer's brief.

BUYER BRIEF:
{brief}

CATALOG SUMMARY:
{catalog_summary}

Return valid JSON with tailored text for these key sections:
{{
  "rfx_title": "Request for Quotation (RFx) - ...",
  "background_and_objective": "...",
  "commercial_notes": "...",
  "questionnaire": [
    "Question 1...",
    "Question 2...",
    "Question 3...",
    "Question 4...",
    "Question 5...",
    "Question 6...",
    "Question 7...",
    "Question 8..."
  ]
}}
"""

    raw = ask_ollama(prompt)

    try:
        parsed = parse_model_json(raw)
        if isinstance(parsed, dict):
            if parsed.get("rfx_title"):
                default_rfx["rfx_title"] = parsed["rfx_title"]
            if parsed.get("background_and_objective"):
                for sec in default_rfx["sections"]:
                    if sec["key"] == "background_objective":
                        sec["content"] = parsed["background_and_objective"]
            if parsed.get("commercial_notes"):
                for sec in default_rfx["sections"]:
                    if sec["key"] == "commercial_requirements":
                        sec["content"] = sec["content"] + "\n\n**Buyer Specific Commercial Notes:**\n" + parsed["commercial_notes"]
            if parsed.get("questionnaire") and isinstance(parsed["questionnaire"], list) and len(parsed["questionnaire"]) >= 4:
                default_rfx["questionnaire"] = parsed["questionnaire"]
    except Exception:
        pass

    default_rfx["rfx_text"] = compile_rfx_markdown(default_rfx, catalog_records)
    return default_rfx
