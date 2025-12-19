from docling.document_converter import DocumentConverter
from pathlib import Path
import json
import argparse

def extract_to_json(source_path: Path, output_path: Path):
    """
    Converts a PDF/DOCX/TXT/URL to structured JSON using Docling.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    converter = DocumentConverter()
    result = converter.convert(str(source_path))
    document = result.document
    json_output = document.export_to_dict()

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_output, f, indent=2, ensure_ascii=False)

    print(f" JSON saved at: {output_path}")
    return output_path


def main(user_id: str, session_id: str):
    """
    ParsePilot-compatible wrapper.
    Reads from source/original.pdf and writes to work/extracted.json.
    """
    base_dir = Path("data") / "users" / user_id / "sessions" / session_id
    source_dir = base_dir / "source"
    work_dir = base_dir / "work"

    # Auto-detect uploaded file (could be PDF, DOCX, or TXT)
    supported_exts = ("pdf", "docx", "txt")
    source_file = None
    for ext in supported_exts:
        candidate = source_dir / f"original.{ext}"
        if candidate.exists():
            source_file = candidate
            break

    if not source_file:
        raise FileNotFoundError(
            f"No supported file found in {source_dir}. Expected one of: {supported_exts}"
        )

    output_path = work_dir / "extracted.json"
    extract_to_json(source_file, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract structured JSON using Docling.")
    parser.add_argument("--user_id", required=True, help="User ID")
    parser.add_argument("--session_id", required=True, help="Session ID")
    args = parser.parse_args()

    main(args.user_id, args.session_id)
