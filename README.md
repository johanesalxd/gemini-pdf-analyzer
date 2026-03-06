# Gemini PDF Analyzer

A CLI tool that downloads a PDF and uses the Google Gemini 1.5 Pro model to analyze it via the File API.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) for package management
- Google Application Default Credentials (ADC) configured locally
  ```bash
  gcloud auth application-default login
  ```

## Installation

```bash
uv pip install -r requirements.txt
```

## Usage

```bash
python analyze_pdf_gemini.py <pdf_url> "<prompt>"
```

### Example

```bash
python analyze_pdf_gemini.py https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf "Summarize this document"
```

The tool will:
1. Download the PDF locally
2. Upload it to Gemini
3. Wait for it to become active
4. Run your prompt against the PDF
5. Output the result and save a timestamped report in the `./reports` folder.