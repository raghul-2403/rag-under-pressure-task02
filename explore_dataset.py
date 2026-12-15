import argparse
import json
from pathlib import Path
import pymupdf


def explore(data_root: Path, manifest_path: Path, pages_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    corpus_version = manifest.get("corpus_version", "unknown")
    documents = manifest.get("documents", [])

    page_records = []
    with pages_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if line:
                page_records.append((line_no, json.loads(line)))

    print(f"Dataset version: {corpus_version}")
    print(f"Manifest documents: {len(documents)} | Page records: {len(page_records)}\n")

    class_stats = {}
    problems = []
    expected_positions = {}

    for doc in documents:
        cls = str(doc["class"])
        doc_id = doc["document_id"]
        rel_path = doc["relative_path"]
        expected_count = int(doc["physical_page_count"])
        expected_positions[doc_id] = set(range(1, expected_count + 1))

        class_stats.setdefault(cls, {"pdfs_opened": 0, "pages_counted": 0})
        pdf_path = data_root / rel_path

        if not pdf_path.is_file():
            problems.append(f"Missing PDF: {rel_path} (document_id={doc_id})")
            continue

        with pymupdf.open(pdf_path) as pdf:
            actual_count = len(pdf)

        class_stats[cls]["pdfs_opened"] += 1
        class_stats[cls]["pages_counted"] += actual_count

        if actual_count != expected_count:
            problems.append(
                f"Page count mismatch for {doc_id} ({rel_path}): expected {expected_count}, got {actual_count}"
            )

    seen_page_ids = set()
    duplicate_page_ids = []
    seen_doc_positions = {}
    duplicate_positions = []
    unknown_doc_records = []

    for line_no, rec in page_records:
        page_id = rec["page_id"]
        doc_id = rec["document_id"]
        pos = int(rec["physical_page_number"])

        if page_id in seen_page_ids:
            duplicate_page_ids.append((line_no, page_id))
        seen_page_ids.add(page_id)

        if doc_id not in expected_positions:
            unknown_doc_records.append((line_no, doc_id, page_id))
            continue

        seen_doc_positions.setdefault(doc_id, set())
        if pos in seen_doc_positions[doc_id]:
            duplicate_positions.append((doc_id, pos, page_id))
        seen_doc_positions[doc_id].add(pos)

    missing_positions = []
    for doc_id, exp_set in expected_positions.items():
        actual_set = seen_doc_positions.get(doc_id, set())
        for missing_pos in sorted(exp_set - actual_set):
            missing_positions.append((doc_id, missing_pos))

    total_pdfs = sum(v["pdfs_opened"] for v in class_stats.values())
    total_pages = sum(v["pages_counted"] for v in class_stats.values())

    print("=== CLASS SUMMARY ===")
    for cls in sorted(class_stats.keys(), key=lambda x: int(x)):
        s = class_stats[cls]
        print(f"Class {cls}: PDFs opened = {s['pdfs_opened']}, Physical pages counted = {s['pages_counted']}")
    print(f"Total: PDFs opened = {total_pdfs}, Physical pages counted = {total_pages}\n")

    print("=== PAGE ID CHECKS ===")
    print(f"Unique Page IDs: {len(seen_page_ids)}")
    print(f"Duplicate Page IDs: {len(duplicate_page_ids)}")
    print(f"Missing page positions: {len(missing_positions)}")
    print(f"Duplicate page positions: {len(duplicate_positions)}")
    print(f"Unknown document records: {len(unknown_doc_records)}\n")

    print("=== PROBLEMS ===")
    if not (problems or duplicate_page_ids or missing_positions or duplicate_positions or unknown_doc_records):
        print("None")
    else:
        for p in problems:
            print(f"- {p}")
        for line_no, pid in duplicate_page_ids:
            print(f"- Duplicate Page ID at line {line_no}: {pid}")
        for doc_id, pos in missing_positions:
            print(f"- Missing page position: {doc_id} physical page {pos}")
        for doc_id, pos, pid in duplicate_positions:
            print(f"- Duplicate page position: {doc_id} physical page {pos} ({pid})")
        for line_no, doc_id, pid in unknown_doc_records:
            print(f"- Unknown document_id at line {line_no}: {doc_id} ({pid})")


def inspect_samples(data_root: Path, manifest_path: Path, pages_path: Path, sample_ids: list[str]) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs_by_id = {d["document_id"]: d for d in manifest.get("documents", [])}
    pages_by_id = {}
    with pages_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                pages_by_id[rec["page_id"]] = rec

    print("\n=== SAMPLE PAGES ===")
    for pid in sample_ids:
        rec = pages_by_id.get(pid)
        if not rec:
            print(f"{pid}: not found")
            continue
        doc = docs_by_id[rec["document_id"]]
        pos = int(rec["physical_page_number"])
        pdf_path = data_root / doc["relative_path"]
        summary = "(PDF missing)"
        if pdf_path.is_file():
            with pymupdf.open(pdf_path) as pdf:
                lines = [ln.strip() for ln in pdf[pos - 1].get_text("text").splitlines() if ln.strip()]
                summary = " / ".join(lines[:6])
        print(f"{pid} -> class={doc['class']}, doc_id={doc['document_id']}, page={pos}, file={doc['relative_path']}")
        print(f"  Preview: {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore NCERT Biology RAG dataset (Task 02).")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("../RAGUnderPressure"),
        help="Directory containing NCERT_RAG_DATA (default: ../RAGUnderPressure)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("../RAGUnderPressure/data/manifest.json"),
        help="Path to manifest.json",
    )
    parser.add_argument(
        "--pages",
        type=Path,
        default=Path("../RAGUnderPressure/data/pages.jsonl"),
        help="Path to pages.jsonl",
    )
    parser.add_argument(
        "--samples",
        nargs="*",
        default=[
            "ncert-bio-v1-C11-BIO-CH01-kebo101-P0002",
            "ncert-bio-v1-C12-BIO-CH01-lebo101-P0002",
        ],
        help="Page IDs to inspect",
    )
    args = parser.parse_args()
    explore(args.data_root, args.manifest, args.pages)
    if args.samples:
        inspect_samples(args.data_root, args.manifest, args.pages, args.samples)


if __name__ == "__main__":
    main()
