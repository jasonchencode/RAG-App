from functools import lru_cache
from openai import OpenAI
from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document
from dotenv import load_dotenv

from custom_types import RAGChunk

load_dotenv()

reader = PDFReader()
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    load_dotenv()
    return OpenAI()


def _parse_page_number(doc: Document, fallback: int) -> int:
    metadata = getattr(doc, "metadata", None) or {}
    raw_page = metadata.get("page_label") or metadata.get("page")
    try:
        return int(raw_page)
    except (TypeError, ValueError):
        return fallback


# Load a PDF and split content into text chunks while preserving page spans across boundaries
def load_and_chunk_pdf(path: str) -> list[RAGChunk]:
    docs = reader.load_data(file=path)

    page_spans: list[tuple[int, int, int]] = []
    parts: list[str] = []
    cursor = 0
    separator = "\n\n"

    for idx, doc in enumerate(docs):
        text = getattr(doc, "text", None)
        if not text or not text.strip():
            continue
        page_num = _parse_page_number(doc, fallback=idx + 1)
        if parts:
            cursor += len(separator)
        start = cursor
        end = start + len(text)
        page_spans.append((start, end, page_num))
        parts.append(text)
        cursor = end

    if not parts:
        return []

    full_text = separator.join(parts)
    nodes = splitter.get_nodes_from_documents([Document(text=full_text)])

    chunks: list[RAGChunk] = []
    last_search_pos = 0
    for node in nodes:
        chunk_text = node.get_content()
        if not chunk_text:
            continue

        start_idx = node.start_char_idx
        end_idx = node.end_char_idx
        if start_idx is None or end_idx is None:
            found = full_text.find(chunk_text, last_search_pos)
            if found == -1:
                found = full_text.find(chunk_text)
            if found != -1:
                start_idx = found
                end_idx = found + len(chunk_text)

        page_number = None
        page_end = None
        if start_idx is not None and end_idx is not None:
            last_search_pos = start_idx
            matching_pages = [
                page_num
                for span_start, span_end, page_num in page_spans
                if span_start < end_idx and span_end > start_idx
            ]
            if matching_pages:
                page_number = matching_pages[0]
                page_end = matching_pages[-1]

        chunks.append(
            RAGChunk(
                text=chunk_text,
                chunk_index=len(chunks),
                page_number=page_number,
                page_end=page_end,
            )
        )

    return chunks

# Generate vector embeddings for a list of text strings
def embed_texts(texts: list[str], client: OpenAI | None = None) -> list[list[float]]:
    openai_client = client or get_openai_client()
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]