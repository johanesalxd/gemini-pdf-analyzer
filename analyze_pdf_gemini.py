import sys
import os
import re
import time
import datetime
import tempfile
import requests
import google.genai as genai
from google.genai import types


def main():
    if len(sys.argv) != 3:
        print('Usage: uv run analyze_pdf_gemini.py <pdf_url> "<analysis_prompt>"')
        sys.exit(1)

    pdf_url = sys.argv[1]
    prompt = sys.argv[2]

    client = genai.Client(
        vertexai=True,
        project="johanes-playground",
        location="us-central1",
    )

    try:
        print(f"Downloading {pdf_url}...")
        response = requests.get(pdf_url, stream=True)
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp.write(chunk)
            tmp_path = tmp.name

        try:
            print("Uploading to Gemini File API...")
            gemini_file = client.files.upload(
                file=tmp_path,
                config={"mime_type": "application/pdf"},
            )

            print("Waiting for file to become ACTIVE...")
            while gemini_file.state.name == "PROCESSING":
                print(".", end="", flush=True)
                time.sleep(2)
                gemini_file = client.files.get(name=gemini_file.name)
            print()

            if gemini_file.state.name == "FAILED":
                print("Error: File processing failed in Gemini.")
                sys.exit(1)

            print("Analyzing with gemini-3.1-pro-preview...")
            result = client.models.generate_content(
                model="gemini-3.1-pro-preview",
                contents=[
                    types.Part.from_uri(
                        file_uri=gemini_file.uri,
                        mime_type="application/pdf",
                    ),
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

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    except requests.exceptions.RequestException as e:
        print(f"Error downloading PDF: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
