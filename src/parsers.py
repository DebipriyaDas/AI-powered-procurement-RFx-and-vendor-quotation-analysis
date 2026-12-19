from pathlib import Path
from io import BytesIO
import pandas as pd
import fitz
from docx import Document
from PIL import Image
import pytesseract


def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(('.xlsx', '.xls')):
        sheets = pd.read_excel(BytesIO(raw), sheet_name=None)
        return "\n\n".join(f"SHEET: {s}\n{df.to_csv(index=False)}" for s, df in sheets.items())
    if name.endswith('.docx'):
        doc = Document(BytesIO(raw))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    if name.endswith('.pdf'):
        doc = fitz.open(stream=raw, filetype='pdf')
        return "\n".join(page.get_text() for page in doc)
    if name.endswith(('.png', '.jpg', '.jpeg', '.webp')):
        return pytesseract.image_to_string(Image.open(BytesIO(raw)))
    if name.endswith(('.txt', '.eml')):
        return raw.decode('utf-8', errors='ignore')
    raise ValueError(f"Unsupported file type: {name}")
