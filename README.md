# QuoteIQ — MVP of QuoteIQ for Aerchain

A Streamlit prototype for corrugated-packaging RFx creation, multi-format vendor quotation extraction, normalization, comparison, and natural-language analysis. [Watch the Demo Video](https://drive.google.com/file/d/1roVc08lcyL3jmhRhqc5guI54yQ4WgKBC/view?usp=sharing)

[![Watch Demo Video](https://github.com/user-attachments/assets/f96e2b2d-2083-4f48-849c-d93bdbe0fe3b)](https://drive.google.com/file/d/1roVc08lcyL3jmhRhqc5guI54yQ4WgKBC/view?usp=sharing)

## 1. Setup (Mac)

```bash
cd quoteiq
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Ensure Ollama is running and the model is available:

```bash
ollama serve
ollama pull llama3.2:3b
```

If Ollama is already running, do not start a second server. Update `OLLAMA_MODEL` in `.env` if you prefer another installed model.

For OCR of image quotations, install Tesseract:

```bash
brew install tesseract
```

## 2. Run

```bash
streamlit run app.py
```

## 3. Current prototype scope

- 30 synthetic corrugated packaging catalog items.
- Editable RFx draft generation.
- Upload Excel, PDF, DOCX, image, TXT and EML files.
- Format-specific parsing followed by actual Ollama JSON extraction.
- Basic per-box / per-100 / per-1000 unit normalization.
- Vendor comparison, missing data visibility, analyst Q&A and CSV export.

## 4. Important limitations to address before the live demo

- Currency conversion is deliberately not automatic; use a stated and verified FX rate before cross-currency ranking.
- Specification matching is AI-assisted and needs review; never award solely on an LLM match.
- Landed-cost comparison needs explicit freight, tax and other charges.
- The first version does not yet enforce a formal quality pass/fail gate or solve a constrained award optimization problem.
- The LLM analyst is grounded in extracted records but should not be trusted for arithmetic. Add deterministic analytics tools for totals, missing-line counts, vendor rankings and constrained allocation before the final demo.
- Tesseract must be installed separately for scanned-image OCR.

## 5. Demo safety

Use synthetic data only. Clearly label assumptions, source evidence, missing fields and items requiring buyer verification.
