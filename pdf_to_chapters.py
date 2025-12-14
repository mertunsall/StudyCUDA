#!/usr/bin/env python3
"""Extract PDF chapters to markdown files."""
import fitz
import re
from pathlib import Path

PDF_PATH = "/Users/mert/Downloads/Programming Massively Parallel Processors.pdf"
OUTPUT_DIR = Path("/Users/mert/Desktop/pdfbreaker/chapters")


def slugify(text: str) -> str:
    """Convert title to filename-safe slug."""
    text = re.sub(r'[^\w\s-]', '', text.lower())
    return re.sub(r'[-\s]+', '-', text).strip('-')


def extract_text_from_pages(doc: fitz.Document, start_page: int, end_page: int) -> str:
    """Extract text from a range of pages (1-indexed, inclusive)."""
    text_blocks = []
    for page_num in range(start_page - 1, end_page):  # fitz uses 0-indexed
        page = doc[page_num]
        text_blocks.append(page.get_text("text"))
    return "\n\n".join(text_blocks)


def main():
    doc = fitz.open(PDF_PATH)
    toc = doc.get_toc()
    
    # Find all level-1 entries (chapters, appendices, etc.)
    level1_entries = [(i, level, title, page) for i, (level, title, page) in enumerate(toc) if level == 1]
    
    # Filter to only chapters and appendices
    chapters = []
    for idx, (i, level, title, page) in enumerate(level1_entries):
        if title.startswith("Chapter") or title.startswith("Appendix"):
            # Find the end page (start of next level-1 entry minus 1)
            if idx + 1 < len(level1_entries):
                end_page = level1_entries[idx + 1][3] - 1
            else:
                end_page = doc.page_count
            chapters.append((title, page, end_page))
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    for title, start_page, end_page in chapters:
        print(f"Extracting: {title} (pages {start_page}-{end_page})")
        
        # Extract text
        content = extract_text_from_pages(doc, start_page, end_page)
        
        # Create markdown with title header
        markdown = f"# {title}\n\n{content}"
        
        # Generate filename
        filename = slugify(title) + ".md"
        output_path = OUTPUT_DIR / filename
        
        output_path.write_text(markdown, encoding="utf-8")
        print(f"  -> {output_path}")
    
    doc.close()
    print(f"\nDone! Extracted {len(chapters)} chapters to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

