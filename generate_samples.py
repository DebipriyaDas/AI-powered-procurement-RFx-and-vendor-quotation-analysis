import os
from pathlib import Path
import pandas as pd
import fitz  # PyMuPDF
from docx import Document
from PIL import Image, ImageDraw, ImageFont

from src.catalog import catalog_df

def generate_all_samples():
    sample_dir = Path("sample_docs")
    sample_dir.mkdir(exist_ok=True)
    catalog = catalog_df()

    # ----------------------------------------------------
    # 1. Vendor Alpha - Excel (30 items)
    # ----------------------------------------------------
    alpha_rows = []
    for i, row in catalog.iterrows():
        base_price = 28.0 + (i % 7) * 4.5 + (i // 5) * 6.0
        alpha_rows.append({
            "Item ID": row["item_id"],
            "Description": row["description"],
            "Ply": row["ply"],
            "GSM": row["gsm"],
            "Dimensions": row["dimensions"],
            "Quantity": row["quantity"],
            "Unit Price (INR)": round(base_price, 2),
            "Unit": "per box",
            "Lead Time (days)": 14,
            "Freight": "Included",
            "Payment Terms": "Net 30 days"
        })
    alpha_df = pd.DataFrame(alpha_rows)
    alpha_path = sample_dir / "vendor_alpha_quotation.xlsx"
    alpha_df.to_excel(alpha_path, index=False, sheet_name="Quotation")
    print(f"Generated {alpha_path} with {len(alpha_df)} rows")

    # ----------------------------------------------------
    # 2. Vendor Beta - PDF (30 items)
    # ----------------------------------------------------
    beta_pdf_path = sample_dir / "vendor_beta_quotation.pdf"
    doc = fitz.open()

    # Header / Meta
    header_text = (
        "VENDOR BETA PACKAGING SOLUTIONS PVT LTD\n"
        "Commercial Quotation & Rate Card\n"
        "Quotation Ref: VB-2026-RFQ-091 | Date: 15-Dec-2026 | Validity: 45 days\n"
        "Currency: INR | Payment Terms: Net 45 days | Lead Time: 10 days\n"
        "Freight: Freight paid for orders above INR 50,000 | Taxes: 18% GST Extra\n"
        "Discounts: 5% volume discount applies for total order value > INR 100,000\n"
        "--------------------------------------------------------------------------------------------------------------------\n"
    )

    page = doc.new_page(width=595, height=842)  # A4
    y = 30
    page.insert_text((30, y), header_text, fontsize=9, fontname="helv")
    y += 90

    table_header = f"{'Item ID':<10} | {'Description':<22} | {'Qty':<8} | {'Unit Price (INR)':<18} | {'Unit':<12} | {'Specs':<20}"
    page.insert_text((30, y), table_header, fontsize=8, fontname="cour")
    y += 12
    page.insert_text((30, y), "-" * 105, fontsize=8, fontname="cour")
    y += 12

    for i, row in catalog.iterrows():
        base_price = 26.5 + (i % 6) * 5.0 + (i // 4) * 5.5
        line = f"{row['item_id']:<10} | {row['description']:<22} | {row['quantity']:<8} | {base_price:<18.2f} | {'per box':<12} | {row['ply']} {row['gsm']}GSM"
        
        if y > 800:
            page = doc.new_page(width=595, height=842)
            y = 30
            page.insert_text((30, y), "VENDOR BETA QUOTATION (Continued)\n" + "-" * 105, fontsize=8, fontname="cour")
            y += 24

        page.insert_text((30, y), line, fontsize=8, fontname="cour")
        y += 14

    doc.save(beta_pdf_path)
    print(f"Generated {beta_pdf_path} with 30 items")

    # ----------------------------------------------------
    # 3. Vendor Gamma - DOCX (30 items)
    # ----------------------------------------------------
    gamma_docx_path = sample_dir / "vendor_gamma_quotation.docx"
    doc_docx = Document()
    doc_docx.add_heading("Vendor Gamma Packaging Ltd - Quotation", level=1)
    doc_docx.add_paragraph("Quotation Reference: VG/2026/1108 | Validity: 30 days")
    doc_docx.add_paragraph("Commercial Terms: Currency: INR | Payment Terms: Net 30 days | Lead Time: 12 days | Freight: Ex-works | Taxes: 18% GST Extra | Discounts: None")
    doc_docx.add_paragraph("We are pleased to submit our formal price quotation for the requested 30 packaging items as follows:")

    table = doc_docx.add_table(rows=1, cols=6)
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Item ID"
    hdr_cells[1].text = "Description"
    hdr_cells[2].text = "Quantity"
    hdr_cells[3].text = "Unit Price (INR)"
    hdr_cells[4].text = "Unit"
    hdr_cells[5].text = "Specifications"

    for i, row in catalog.iterrows():
        base_price = 27.0 + (i % 8) * 4.0 + (i // 6) * 7.0
        row_cells = table.add_row().cells
        row_cells[0].text = row["item_id"]
        row_cells[1].text = row["description"]
        row_cells[2].text = str(row["quantity"])
        row_cells[3].text = f"{base_price:.2f}"
        row_cells[4].text = "per box"
        row_cells[5].text = f"{row['ply']}, {row['gsm']} GSM, {row['dimensions']}"

    doc_docx.save(gamma_docx_path)
    print(f"Generated {gamma_docx_path} with 30 items")

    # ----------------------------------------------------
    # 4. Vendor Delta - PNG Image (30 items rate card)
    # ----------------------------------------------------
    delta_png_path = sample_dir / "vendor_delta_quotation.png"
    img_width, img_height = 1400, 1100
    img = Image.new("RGB", (img_width, img_height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        font_header = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        font_text = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 15)
    except Exception:
        font_title = font_header = font_text = ImageFont.load_default()

    draw.text((40, 20), "VENDOR DELTA PACKAGING - OFFICIAL RATE CARD", fill=(0, 0, 0), font=font_title)
    draw.text((40, 55), "Currency: INR | Payment Terms: Net 15 days | Lead Time: 15 days | Freight: Included | Taxes: Included | Validity: 15 days", fill=(50, 50, 50), font=font_header)
    draw.line([(40, 85), (1360, 85)], fill=(0, 0, 0), width=2)

    col1_x = 40
    col2_x = 720
    header_str = "SKU ID   | Description          | Qty   | Price (INR) | Unit"
    draw.text((col1_x, 95), header_str, fill=(0, 0, 0), font=font_text)
    draw.text((col2_x, 95), header_str, fill=(0, 0, 0), font=font_text)
    draw.line([(40, 120), (1360, 120)], fill=(100, 100, 100), width=1)

    for i, row in catalog.iterrows():
        base_price = 25.5 + (i % 5) * 6.0 + (i // 5) * 5.0
        line_str = f"{row['item_id']:<8} | {row['description']:<20} | {row['quantity']:<5} | {base_price:>10.2f}  | per box"
        
        if i < 15:
            y_pos = 130 + i * 28
            draw.text((col1_x, y_pos), line_str, fill=(0, 0, 0), font=font_text)
        else:
            y_pos = 130 + (i - 15) * 28
            draw.text((col2_x, y_pos), line_str, fill=(0, 0, 0), font=font_text)

    img.save(delta_png_path, dpi=(300, 300))
    print(f"Generated {delta_png_path} with 30 items")

    # ----------------------------------------------------
    # 5. Vendor Epsilon - TXT Email (27 items)
    # ----------------------------------------------------
    epsilon_txt_path = sample_dir / "vendor_epsilon_quotation.txt"
    email_lines = [
        "From: sales@epsilonpack.com",
        "To: procurement@buyer.com",
        "Date: Thu, 18 Dec 2026 14:22:00 +0530",
        "Subject: Re: RFx Sourcing Quotation - Corrugated Cartons",
        "",
        "Dear Procurement Team,",
        "",
        "Thank you for inviting Vendor Epsilon to participate in this RFx.",
        "We are pleased to offer our commercial quotation for 27 items.",
        "Commercial Terms:",
        "- Currency: INR",
        "- Payment Terms: Net 60 days",
        "- Delivery Lead Time: 21 days",
        "- Freight: Freight extra at actuals (approx 5%)",
        "- Taxes: 18% GST Extra",
        "- Discounts: None",
        "- Quotation Validity: 30 days",
        "",
        "Please note: Due to current production capacity, we are UNABLE to quote for PKG-028, PKG-029, and PKG-030.",
        "",
        "Item-wise Quotation Details:",
        "--------------------------------------------------------------------------------",
        "Item ID  | Description            | Quantity | Quoted Unit Price | Unit",
        "--------------------------------------------------------------------------------"
    ]

    for i in range(27):
        row = catalog.iloc[i]
        base_price = 29.0 + (i % 7) * 3.5 + (i // 3) * 4.0
        email_lines.append(
            f"{row['item_id']}  | {row['description']:<22} | {row['quantity']:<8} | INR {base_price:.2f}         | per box"
        )

    email_lines.extend([
        "--------------------------------------------------------------------------------",
        "",
        "Items PKG-028, PKG-029, PKG-030: NO QUOTE / OUT OF CAPACITY.",
        "",
        "Best regards,",
        "Rajesh Kumar",
        "Senior Commercial Manager",
        "Vendor Epsilon Packaging"
    ])

    with open(epsilon_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(email_lines))
    print(f"Generated {epsilon_txt_path} with 27 items")

if __name__ == "__main__":
    generate_all_samples()
