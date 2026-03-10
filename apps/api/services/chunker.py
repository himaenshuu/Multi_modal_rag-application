import io
import re
from typing import Any
import requests
from bs4 import BeautifulSoup
from config import settings


def split_text_recursive(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    if not text:
        return []
    
    separators = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]
    
    def _split(text_segment: str, seps: list[str]) -> list[str]:
        if len(text_segment) <= chunk_size or not seps:
            return [text_segment.strip()] if text_segment.strip() else []
        
        sep = seps[0]
        splits = text_segment.split(sep) if sep else list(text_segment)
        good_splits = []
        current_chunk = ""
        
        for s in splits:
            candidate = current_chunk + (sep if current_chunk else "") + s
            if len(candidate) <= chunk_size:
                current_chunk = candidate
            else:
                if current_chunk:
                    good_splits.append(current_chunk.strip())
                if len(s) > chunk_size and len(seps) > 1:
                    good_splits.extend(_split(s, seps[1:]))
                else:
                    current_chunk = s
                    
        if current_chunk:
            good_splits.append(current_chunk.strip())
            
        return [c for c in good_splits if c]

    raw_chunks = _split(text, separators)
    
    # Add overlap if needed
    if chunk_overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks
        
    return raw_chunks


def parse_and_chunk_pdf(file_bytes: bytes, source_title: str) -> list[dict[str, Any]]:
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        chunks: list[dict[str, Any]] = []
        chunk_index = 0

        for page_idx, page in enumerate(reader.pages):
            page_text = page.extract_text() or ""
            page_chunks = split_text_recursive(page_text, chunk_size=1000, chunk_overlap=200)
            for chunk in page_chunks:
                chunks.append({
                    "content": chunk,
                    "source_title": source_title,
                    "modality": "pdf",
                    "page_number": page_idx + 1,
                    "chunk_index": chunk_index,
                })
                chunk_index += 1

        return chunks
    except (ImportError, Exception):
        text = file_bytes.decode("utf-8", errors="replace")
        return parse_and_chunk_raw_text(text, source_title, "pdf")


import ipaddress
import socket
import urllib.parse


def is_safe_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(parsed.hostname))
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
    except Exception:
        return False


def parse_and_chunk_url(url: str, source_title: str) -> list[dict[str, Any]]:
    if not is_safe_url(url):
        raise ValueError("URL target is invalid or refers to a private/internal network address.")

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) VortexAI/1.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    
    for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        element.extract()

    text = soup.get_text(separator="\n", strip=True)
    text_chunks = split_text_recursive(text, chunk_size=1000, chunk_overlap=200)

    chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(text_chunks):
        chunks.append({
            "content": chunk,
            "source_title": source_title or url,
            "source_url": url,
            "modality": "url",
            "chunk_index": idx,
        })

    return chunks


def parse_and_chunk_research_paper(file_bytes: bytes, source_title: str) -> list[dict[str, Any]]:
    try:
        grobid_url = f"{settings.GROBID_URL}/api/processFulltextDocument"
        files = {"input": ("paper.pdf", file_bytes, "application/pdf")}
        resp = requests.post(grobid_url, files=files, timeout=30)
        
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "xml")
            chunks: list[dict[str, Any]] = []
            chunk_idx = 0

            abstract = soup.find("abstract")
            if abstract and abstract.text.strip():
                chunks.append({
                    "content": f"Abstract: {abstract.text.strip()}",
                    "source_title": source_title,
                    "modality": "research_paper",
                    "section": "Abstract",
                    "chunk_index": chunk_idx,
                })
                chunk_idx += 1

            for div in soup.find_all("div"):
                head = div.find("head")
                section_title = head.text.strip() if head else "Section"
                p_tags = div.find_all("p")
                div_text = "\n".join(p.text.strip() for p in p_tags if p.text.strip())
                
                if div_text:
                    section_chunks = split_text_recursive(div_text, chunk_size=1000, chunk_overlap=200)
                    for sc in section_chunks:
                        chunks.append({
                            "content": f"[{section_title}] {sc}",
                            "source_title": source_title,
                            "modality": "research_paper",
                            "section": section_title,
                            "chunk_index": chunk_idx,
                        })
                        chunk_idx += 1

            if chunks:
                return chunks
    except Exception:
        pass

    return parse_and_chunk_pdf(file_bytes, source_title)


def parse_and_chunk_image(file_bytes: bytes, mime_type: str, source_title: str) -> list[dict[str, Any]]:
    if not settings.GEMINI_API_KEY:
        return [{
            "content": f"[Image uploaded: {source_title}] No Gemini API key provided for OCR transcription.",
            "source_title": source_title,
            "modality": "image",
            "chunk_index": 0,
        }]

    try:
        import google.generativeai as genai
        model = genai.GenerativeModel(settings.GEMINI_LLM_MODEL)
        image_part = {
            "mime_type": mime_type,
            "data": file_bytes,
        }
        prompt = (
            "Extract all readable text, labels, tables, diagrams, and visual information from this image in detail. "
            "Preserve exact numbers, code snippets, architectural relationships, and descriptions."
        )
        
        response = model.generate_content([image_part, prompt])
        extracted_text = response.text.strip() if response.text else f"[Empty image description: {source_title}]"

        text_chunks = split_text_recursive(extracted_text, chunk_size=1000, chunk_overlap=200)
        chunks: list[dict[str, Any]] = []
        for idx, chunk in enumerate(text_chunks):
            chunks.append({
                "content": chunk,
                "source_title": source_title,
                "modality": "image",
                "chunk_index": idx,
            })

        return chunks
    except Exception as e:
        return parse_and_chunk_raw_text(f"[Image extraction note: {str(e)}]", source_title, "image")


def parse_and_chunk_code(file_bytes: bytes, source_title: str) -> list[dict[str, Any]]:
    text = file_bytes.decode("utf-8", errors="replace")
    blocks = re.split(r'(?=\n(?:def |class |async def |export |function |const |interface |type ))', text)
    
    chunks: list[dict[str, Any]] = []
    chunk_index = 0
    
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if len(block) > 1200:
            sub_chunks = split_text_recursive(block, chunk_size=1000, chunk_overlap=150)
            for sc in sub_chunks:
                chunks.append({
                    "content": sc,
                    "source_title": source_title,
                    "file_path": source_title,
                    "modality": "code",
                    "chunk_index": chunk_index,
                })
                chunk_index += 1
        else:
            chunks.append({
                "content": block,
                "source_title": source_title,
                "file_path": source_title,
                "modality": "code",
                "chunk_index": chunk_index,
            })
            chunk_index += 1

    return chunks if chunks else parse_and_chunk_raw_text(text, source_title, "code")


def parse_and_chunk_spreadsheet(file_bytes: bytes, mime_type: str, source_title: str) -> list[dict[str, Any]]:
    try:
        import pandas as pd
        if "csv" in mime_type or source_title.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(file_bytes))
        else:
            df = pd.read_excel(io.BytesIO(file_bytes))

        chunks: list[dict[str, Any]] = []
        chunk_index = 0
        batch_size = 30

        for start_row in range(0, len(df), batch_size):
            end_row = min(start_row + batch_size, len(df))
            subset = df.iloc[start_row:end_row]
            markdown_table = subset.to_markdown(index=False)
            
            chunks.append({
                "content": f"Table: {source_title} (Rows {start_row + 1}-{end_row} of {len(df)}):\n\n{markdown_table}",
                "source_title": source_title,
                "modality": "spreadsheet",
                "row_range": f"{start_row + 1}-{end_row}",
                "chunk_index": chunk_index,
            })
            chunk_index += 1

        return chunks
    except (ImportError, Exception):
        text = file_bytes.decode("utf-8", errors="replace")
        return parse_and_chunk_raw_text(text, source_title, "spreadsheet")



def parse_and_chunk_raw_text(text: str, source_title: str, modality: str) -> list[dict[str, Any]]:
    text_chunks = split_text_recursive(text, chunk_size=1000, chunk_overlap=200)
    chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(text_chunks):
        chunks.append({
            "content": chunk,
            "source_title": source_title,
            "modality": modality,
            "chunk_index": idx,
        })
    return chunks
