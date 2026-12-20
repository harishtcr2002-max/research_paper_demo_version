import json
import re
import shutil
import threading
from pathlib import Path

import pymupdf

from backend.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EXTRACTED_DIR,
    MAX_CHUNKS,
    OCR_DPI,
    OCR_ENABLED,
    OCR_LANGUAGES,
    OCR_MIN_PAGE_CHARS,
)
from backend.logger import log_stage

_OCR_READER = None
_OCR_LOCK = threading.Lock()

_TITLE_EXCLUSIONS = re.compile(
    r"^(abstract|introduction|keywords?|contents|table of contents|references|"
    r"acknowledgements?|appendix|supplementary materials?)\b|"
    r"^(arxiv:|doi:|https?://|www\.)|@|"
    r"\b(university|department of|school of|institute of|laboratory|proceedings of)\b",
    re.IGNORECASE,
)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))[:80]
    return cleaned.strip("._") or "paper"


def _ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        with _OCR_LOCK:
            if _OCR_READER is None:
                try:
                    import easyocr
                except ImportError as exc:
                    raise RuntimeError(
                        "OCR is enabled but EasyOCR is not installed. "
                        "Run: pip install -r requirements-ocr.txt"
                    ) from exc
                log_stage("pdf", "OCR_INITIALIZATION", "STARTED", f"languages={OCR_LANGUAGES}")
                _OCR_READER = easyocr.Reader(OCR_LANGUAGES, gpu=False)
                log_stage("pdf", "OCR_INITIALIZATION", "SUCCESS", "EasyOCR reader initialized")
    return _OCR_READER


def _first_page_printed_title(page) -> str | None:
    """Heuristically detect the visible title from the first-page text layout."""
    page_dict = page.get_text("dict")
    page_height = float(page.rect.height or 1)
    candidates = []

    for block in page_dict.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        block_lines = []
        font_sizes = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            size = max((float(span.get("size", 0)) for span in spans), default=0.0)
            font_sizes.extend(float(span.get("size", 0)) for span in spans)
            block_lines.append((text, size))

        if not block_lines:
            continue
        bbox = block.get("bbox", (0, 0, 0, 0))
        y0 = float(bbox[1])
        if y0 > page_height * 0.52:
            continue
        combined = " ".join(text for text, _ in block_lines)
        combined = re.sub(r"\s+", " ", combined).strip()
        if not (8 <= len(combined) <= 280):
            continue
        if _TITLE_EXCLUSIONS.search(combined):
            continue
        if re.fullmatch(r"[\W\d_]+", combined):
            continue

        max_size = max(font_sizes, default=0.0)
        if max_size <= 0:
            continue
        # Main titles are typically among the largest text blocks and occur
        # near the top of page one. Slightly reward longer multi-line blocks.
        score = (max_size * 2.0) - ((y0 / page_height) * 5.0) + min(len(combined), 120) / 120.0
        candidates.append((score, y0, combined, max_size))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    selected = candidates[0]
    title = selected[2]
    title = re.sub(r"\s+", " ", title).strip(" -–—:;,.\n")
    return title or None


def _metadata_title_is_usable(value: str | None, filename_stem: str) -> bool:
    if not value:
        return False
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    if len(cleaned) < 5 or len(cleaned) > 280:
        return False
    if cleaned.lower() in {"untitled", "microsoft word", "document", filename_stem.lower()}:
        return False
    return not bool(re.match(r"^(https?://|www\.)", cleaned, re.IGNORECASE))


def _title_from_plain_text(text: str) -> str | None:
    for line in text.splitlines():
        candidate = re.sub(r"\s+", " ", line).strip()
        if not (8 <= len(candidate) <= 220):
            continue
        if _TITLE_EXCLUSIONS.search(candidate):
            continue
        if re.fullmatch(r"[\W\d_]+", candidate):
            continue
        return candidate
    return None


def _first_page_text_fallback(page) -> str | None:
    return _title_from_plain_text(page.get_text("text"))


def _extract_title(first_page, pdf_metadata: dict, file_path: str) -> tuple[str, str]:
    filename_stem = Path(file_path).stem

    printed_title = _first_page_printed_title(first_page)
    if printed_title:
        return printed_title, "first_page_layout"

    metadata_title = str(pdf_metadata.get("title") or "").strip()
    if _metadata_title_is_usable(metadata_title, filename_stem):
        return re.sub(r"\s+", " ", metadata_title), "pdf_metadata"

    text_title = _first_page_text_fallback(first_page)
    if text_title:
        return text_title, "first_page_text_fallback"

    return filename_stem.replace("_", " ").strip() or "Untitled paper", "filename_fallback"


def extract_pdf(file_path: str, run_id: str, paper_id: str):
    """Extract searchable text, scanned-page OCR, raster figures, and tables."""
    safe_paper_id = _safe_name(paper_id)
    target = (EXTRACTED_DIR / safe_paper_id).resolve()
    if not target.is_relative_to(EXTRACTED_DIR.resolve()):
        raise ValueError("Invalid paper identifier for extraction directory.")
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)

    images_dir = target / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    page_texts: list[str] = []
    ocr_pages: list[int] = []
    no_text_pages: list[int] = []
    figures: list[dict] = []
    tables: list[dict] = []
    raw_text_char_count = 0

    log_stage(run_id, "PDF_VALIDATION", "STARTED", str(Path(file_path).name))
    try:
        doc = pymupdf.open(file_path)
    except Exception as exc:
        raise ValueError(f"Could not open the uploaded PDF: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise ValueError("This PDF is password-protected. Upload an unlocked PDF.")
        page_count = len(doc)
        if page_count == 0:
            raise ValueError("The PDF contains no pages.")
        pdf_metadata = doc.metadata or {}
        title, title_source = _extract_title(doc[0], pdf_metadata, file_path)
        author = str(pdf_metadata.get("author") or "").strip()

        log_stage(run_id, "PDF_VALIDATION", "SUCCESS", f"pages={page_count}")

        for page_index, page in enumerate(doc):
            page_number = page_index + 1
            text = page.get_text("text").strip()
            source_text_length = len(text)
            raw_text_char_count += source_text_length

            if source_text_length < OCR_MIN_PAGE_CHARS:
                if OCR_ENABLED:
                    log_stage(run_id, "OCR_PAGE", "STARTED", f"page={page_number}")
                    try:
                        pixmap = page.get_pixmap(dpi=OCR_DPI, alpha=False)
                        recognized = _ocr_reader().readtext(
                            pixmap.tobytes("png"), detail=0, paragraph=True
                        )
                        ocr_text = "\n".join(str(item) for item in recognized).strip()
                        if ocr_text:
                            text = ocr_text
                            ocr_pages.append(page_number)
                            log_stage(
                                run_id, "OCR_PAGE", "SUCCESS",
                                f"page={page_number}, chars={len(ocr_text)}",
                            )
                        else:
                            no_text_pages.append(page_number)
                            log_stage(
                                run_id, "OCR_PAGE", "WARNING",
                                f"page={page_number}, OCR returned no text",
                            )
                    except Exception as exc:
                        no_text_pages.append(page_number)
                        log_stage(
                            run_id, "OCR_PAGE", "FAILED",
                            f"page={page_number}, error={exc}",
                        )
                else:
                    no_text_pages.append(page_number)
                    log_stage(
                        run_id, "OCR_PAGE", "SKIPPED",
                        f"page={page_number}; OCR_ENABLED=false",
                    )

            page_texts.append(f"\n[PAGE {page_number}]\n{text}" if text else f"\n[PAGE {page_number}]\n")

            # Best-effort embedded raster image extraction. Vector drawings are
            # not rasterized or interpreted by this extraction step.
            seen_xrefs = set()
            for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                xref = image_info[0]
                if not xref or xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)
                try:
                    extracted = doc.extract_image(xref)
                    extension = re.sub(r"[^A-Za-z0-9]", "", extracted.get("ext", "png")) or "png"
                    image_name = f"page_{page_number:03d}_image_{image_index:02d}.{extension}"
                    (images_dir / image_name).write_bytes(extracted["image"])
                    figures.append(
                        {
                            "page": page_number,
                            "file": f"images/{image_name}",
                            "width": extracted.get("width"),
                            "height": extracted.get("height"),
                        }
                    )
                except Exception as exc:
                    log_stage(
                        run_id, "IMAGE_EXTRACTION", "WARNING",
                        f"page={page_number}, image={image_index}, error={exc}",
                    )

            try:
                found_tables = page.find_tables()
                for table_index, table in enumerate(found_tables.tables, start=1):
                    rows = table.extract()
                    if rows:
                        tables.append(
                            {"page": page_number, "table_index": table_index, "rows": rows}
                        )
            except Exception as exc:
                log_stage(
                    run_id, "TABLE_EXTRACTION", "WARNING",
                    f"page={page_number}, error={exc}",
                )
    finally:
        doc.close()

    # A scanned first page has no selectable layout text. When OCR succeeds,
    # use its first plausible line as a title only if metadata/title detection
    # also failed and the filename would otherwise be displayed as the title.
    if title_source == "filename_fallback" and 1 in ocr_pages and page_texts:
        ocr_first_page = re.sub(r"^\s*\[PAGE 1\]", "", page_texts[0]).strip()
        ocr_title = _title_from_plain_text(ocr_first_page)
        if ocr_title:
            title, title_source = ocr_title, "first_page_ocr"

    extracted_text = "\n".join(page_texts).strip()
    # Page labels do not count as extracted content. This fixes the old test
    # where '[PAGE 1]' made an empty scanned PDF appear to contain text.
    actual_text = "\n".join(
        item for item in page_texts if re.sub(r"\[PAGE \d+\]", "", item).strip()
    ).strip()
    if not actual_text or len(actual_text) < 10:
        if OCR_ENABLED:
            reason = "OCR was enabled, but no readable text was detected."
        else:
            reason = (
                "No selectable text was found. This may be a scanned PDF. "
                "Install OCR dependencies with 'pip install -r requirements-ocr.txt' "
                "and set OCR_ENABLED=true in .env."
            )
        raise ValueError(reason)

    headings = []
    for line in actual_text.splitlines():
        clean_line = line.strip()
        if 3 <= len(clean_line) <= 100 and (
            clean_line.isupper()
            or re.match(r"^(\d+(\.\d+)*\.?\s+)[A-Z]", clean_line)
        ):
            headings.append(clean_line)

    (target / "extracted_text.txt").write_text(extracted_text, encoding="utf-8")
    (target / "tables.json").write_text(
        json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (target / "figures.json").write_text(
        json.dumps(figures, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    metadata_out = {
        "title": title,
        "title_source": title_source,
        "author": author,
        "subject": str(pdf_metadata.get("subject") or ""),
        "page_count": page_count,
        "headings": headings[:100],
        "ocr_pages": ocr_pages,
        "pages_without_text": no_text_pages,
        "original_selectable_text_chars": raw_text_char_count,
        "extracted_text_chars": len(actual_text),
        "figure_count": len(figures),
        "table_count": len(tables),
        "extracted_dir": str(target),
    }
    assets = {
        "figures": figures,
        "tables": tables,
        "extracted_dir": str(target),
    }

    log_stage(
        run_id, "PDF_EXTRACTION", "SUCCESS",
        f"pages={page_count}, chars={len(actual_text)}, figures={len(figures)}, "
        f"tables={len(tables)}, OCR_pages={ocr_pages}, no_text_pages={no_text_pages}, "
        f"title_source={title_source}",
    )
    return {"text": extracted_text, "metadata": metadata_out, "assets": assets}


def chunk_text(text: str) -> list[str]:
    """Create overlapping chunks; never silently discard text after MAX_CHUNKS."""
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized) and (MAX_CHUNKS == 0 or len(chunks) < MAX_CHUNKS):
        end = min(start + CHUNK_SIZE, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind("\n", start, end)
            if boundary > start + int(CHUNK_SIZE * 0.65):
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            start = len(normalized)
            break
        start = max(end - CHUNK_OVERLAP, start + 1)

    if start < len(normalized):
        raise ValueError(
            f"This paper needs more than MAX_CHUNKS={MAX_CHUNKS}. "
            "Increase MAX_CHUNKS in .env or set MAX_CHUNKS=0 for unlimited chunks. "
            "No trailing paper content was silently omitted."
        )
    return chunks
