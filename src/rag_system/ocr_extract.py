from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple
import xml.etree.ElementTree as ET

# Notes:
# - We use Python's stdlib ElementTree to avoid extra dependencies.
# - The extractor is heuristic-based by default but supports an explicit --xpath.
# - Namespaces are ignored by stripping them during traversal.


def _iter_all_text(el: ET.Element) -> Iterable[str]:
    # Yield text from element and its children
    if el.text:
        yield el.text
    for child in list(el):
        yield from _iter_all_text(child)
    if el.tail:
        yield el.tail


def _strip_namespace(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    if ":" in tag:
        return tag.split(":", 1)[-1]
    return tag


def _collect_candidate_text(root: ET.Element) -> List[str]:
    # Heuristics to locate OCR text blocks
    # 1) Direct tags commonly used for OCR text
    tag_candidates = {
        "ocr", "text", "content", "plaintext", "fulltext", "body",
        # ALTO XML common: String/@CONTENT inside TextLine -> we don't have XPath, so fall back below
        # hOCR is HTML-ish; if used, text under body is often sufficient
    }

    texts: List[str] = []

    # Pass 1: direct tag matches (case-insensitive, namespace-agnostic)
    for el in root.iter():
        tag = _strip_namespace(el.tag).lower()
        if tag in tag_candidates:
            chunk = " ".join(list(_iter_all_text(el)))
            if chunk.strip():
                texts.append(chunk)

    if texts:
        return texts

    # Pass 2: elements with attribute name indicating OCR
    for el in root.iter():
        # Common attribute names: name, type, class, id
        for attr in ("name", "type", "class", "id", "KEY", "Key", "k"):
            val = el.attrib.get(attr)
            if not val:
                continue
            if str(val).strip().lower() in {"ocr", "text", "content", "fulltext", "plaintext"}:
                chunk = " ".join(list(_iter_all_text(el)))
                if chunk.strip():
                    texts.append(chunk)
    if texts:
        return texts

    # Pass 3: ALTO XML lightweight handling: concatenate CONTENT attributes of String elements
    # This catches many ABBYY/ALTO exports
    strings: List[str] = []
    for el in root.iter():
        tag = _strip_namespace(el.tag).lower()
        if tag == "string":
            content = el.attrib.get("CONTENT") or el.attrib.get("content")
            if content:
                strings.append(content)
    if strings:
        return [" ".join(strings)]

    # Pass 4: fallback - all text under the root
    all_text = " ".join(list(_iter_all_text(root)))
    if all_text.strip():
        return [all_text]

    return []


def _extract_with_xpath(root: ET.Element, xpath: str) -> List[str]:
    # ElementTree only supports a subset of XPath. We'll try findall directly.
    try:
        found = root.findall(xpath)
    except SyntaxError:
        found = []
    texts: List[str] = []
    for el in found:
        chunk = " ".join(list(_iter_all_text(el)))
        if chunk.strip():
            texts.append(chunk)
    return texts


def extract_file(xml_path: Path, out_dir: Path, xpath: Optional[str] = None, encoding: str = "utf-8") -> Tuple[Path, Optional[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception as e:
        return (xml_path, f"Failed to parse XML: {e}")

    texts: List[str] = []
    if xpath:
        texts = _extract_with_xpath(root, xpath)
    if not texts:
        texts = _collect_candidate_text(root)

    if not texts:
        # Write empty file to indicate processed, but signal a warning
        out_path = out_dir / (xml_path.stem + ".txt")
        out_path.write_text("", encoding=encoding)
        return (out_path, "No OCR text found")

    # Combine and normalize whitespace
    combined = "\n\n".join(t.strip() for t in texts if t and t.strip())
    normalized = " ".join(combined.split())  # collapse excessive whitespace while keeping a single space

    out_path = out_dir / (xml_path.stem + ".txt")
    out_path.write_text(normalized + "\n", encoding=encoding)
    return (out_path, None)


def extract_dir(input_dir: Path, output_dir: Path, glob: str = "**/*.xml", xpath: Optional[str] = None, encoding: str = "utf-8") -> List[Tuple[Path, Optional[str]]]:
    results: List[Tuple[Path, Optional[str]]] = []
    for xml_path in input_dir.glob(glob):
        if xml_path.is_file():
            results.append(extract_file(xml_path, output_dir, xpath=xpath, encoding=encoding))
    return results


def main():
    parser = argparse.ArgumentParser(description="Extract OCR text from XML files into .txt for ingestion")
    parser.add_argument("--input", required=True, help="Directory containing XML files (e.g., data_sample)")
    parser.add_argument("--output", default="data", help="Directory to write .txt files (defaults to data)")
    parser.add_argument("--glob", default="**/*.xml", help="Glob pattern for XML files (default: **/*.xml)")
    parser.add_argument("--xpath", default=None, help="Optional XPath to nodes containing OCR text")
    parser.add_argument("--encoding", default="utf-8", help="Text encoding for output files")
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    if not in_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")

    results = extract_dir(in_dir, out_dir, glob=args.glob, xpath=args.xpath, encoding=args.encoding)
    total = len(results)
    errors = [r for r in results if r[1] is not None]
    print(f"Processed {total} XML files. Written to: {out_dir}")
    if errors:
        print(f"Warnings/Errors for {len(errors)} files:")
        for path, err in errors[:20]:
            print(f" - {path}: {err}")
        if len(errors) > 20:
            print(f" ... and {len(errors) - 20} more")


if __name__ == "__main__":
    main()
