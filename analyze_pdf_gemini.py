import sys
import os
import re
import datetime
import requests
import google.genai as genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

GOOGLE_CLOUD_PROJECT = os.environ["GOOGLE_CLOUD_PROJECT"]
GOOGLE_CLOUD_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL", "publishers/google/models/gemini-3.1-pro-preview"
)


def main():
    if len(sys.argv) != 3:
        print('Usage: uv run analyze_pdf_gemini.py <pdf_url> "<analysis_prompt>"')
        sys.exit(1)

    pdf_url = sys.argv[1]
    prompt = sys.argv[2]

    client = genai.Client(
        vertexai=True,
        project=GOOGLE_CLOUD_PROJECT,
        location=GOOGLE_CLOUD_LOCATION,
    )

    try:
        print(f"Downloading {pdf_url}...")
        response = requests.get(pdf_url)
        response.raise_for_status()
        pdf_bytes = response.content
        print(f"Downloaded {len(pdf_bytes):,} bytes. Sending to {GEMINI_MODEL}...")

        result = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[
                types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                prompt,
            ],
        )
        output_text = result.text

        print("\n--- Analysis Result ---\n")
        print(output_text)
        print("\n-----------------------\n")

        os.makedirs("./reports", exist_ok=True)
        filename = pdf_url.split("/")[-1].split("?")[0]
        if not filename.endswith(".pdf"):
            filename = "document.pdf"
        safe_filename = re.sub(r"[^A-Za-z0-9_\-.]", "_", filename)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"./reports/{safe_filename}_{timestamp}.txt"

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(output_text)
        print(f"Report saved to {report_path}")

    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        sys.exit(1)
    except KeyError as e:
        print(
            f"Missing required environment variable: {e}. Copy .env.example to .env and fill in values."
        )
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
