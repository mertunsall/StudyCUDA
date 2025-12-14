#!/usr/bin/env python3
"""Quick script to inspect PDF TOC structure."""
import fitz

pdf_path = "/Users/mert/Downloads/Programming Massively Parallel Processors.pdf"
doc = fitz.open(pdf_path)

print(f"Total pages: {doc.page_count}")
print(f"\nTable of Contents ({len(doc.get_toc())} entries):\n")

for level, title, page in doc.get_toc():
    indent = "  " * (level - 1)
    print(f"{indent}[{level}] p.{page}: {title}")

