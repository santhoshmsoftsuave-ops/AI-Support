"""
RAG Application — Week 3 Assignment
Chunking Strategies: Recursive + Table-Aware
Embeddings: BGE (BAAI/bge-base-en-v1.5)
Vector Store: ChromaDB
LLM: OpenAI (gpt-4o-mini) for answer generation
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chromadb
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

# ---------------------------------------------------------------------------
# Article Metadata Registry
# ---------------------------------------------------------------------------

ARTICLE_METADATA: dict[str, dict] = {
    "A_customer_support.md": {
        "article_id": "ART-001",
        "product_area": "Customer Support",
        "last_updated": "2025-11-01",
    },
    "B_recipes_food.md": {
        "article_id": "ART-002",
        "product_area": "Recipes & Food",
        "last_updated": "2025-09-15",
    },
    "C_hr_policy.md": {
        "article_id": "ART-003",
        "product_area": "HR Policy",
        "last_updated": "2026-01-10",
    },
    "D_insurance_claims.md": {
        "article_id": "ART-004",
        "product_area": "Insurance Claims",
        "last_updated": "2025-10-20",
    },
    "E_developer_docs.md": {
        "article_id": "ART-005",
        "product_area": "Developer Documentation",
        "last_updated": "2025-12-01",
    },
    "F_legal_contracts.md": {
        "article_id": "ART-006",
        "product_area": "Legal Contracts",
        "last_updated": "2026-03-01",
    },
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    source_file: str
    article_id: str
    product_area: str
    last_updated: str
    chunk_id: str
    chunk_index: int
    is_table: bool = False
    strategy: str = ""
    chunk_type: str = "paragraph"   # heading | paragraph | table | list
    section: str = ""               # nearest heading context

    def metadata_dict(self) -> dict:
        return {
            "source_file": self.source_file,
            "article_id": self.article_id,
            "product_area": self.product_area,
            "last_updated": self.last_updated,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "is_table": self.is_table,
            "strategy": self.strategy,
            "chunk_type": self.chunk_type,
            "section": self.section,
        }


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int
    vector_score: float = 0.0  # cosine similarity; set by AdvancedRAGApp for display


# ---------------------------------------------------------------------------
# Chunking Strategies
# ---------------------------------------------------------------------------

def _is_table_block(text: str) -> bool:
    """Return True when the majority of lines look like Markdown table rows."""
    lines = [l for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return False
    pipe_lines = sum(1 for l in lines if l.strip().startswith("|"))
    return pipe_lines / len(lines) >= 0.5


def _recursive_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """
    Pure-Python recursive character splitter.
    Splits on paragraph → sentence → word boundaries until chunks fit.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(t: str, seps: list[str]) -> list[str]:
        if len(t) <= chunk_size or not seps:
            return [t] if t.strip() else []
        sep = seps[0]
        parts = t.split(sep)
        chunks: list[str] = []
        current = ""
        for part in parts:
            candidate = (current + sep + part).lstrip(sep) if current else part
            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(part) > chunk_size:
                    chunks.extend(_split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    raw = _split(text, separators)

    # Apply overlap: each chunk prepends the tail of the previous chunk.
    if chunk_overlap <= 0 or len(raw) <= 1:
        return [c for c in raw if c.strip()]

    overlapped: list[str] = [raw[0]]
    for i in range(1, len(raw)):
        tail = raw[i - 1][-chunk_overlap:]
        overlapped.append(tail + " " + raw[i])
    return [c.strip() for c in overlapped if c.strip()]


class TableAwareChunker:
    """
    Table-aware chunker.
    Detects Markdown table blocks and keeps them as **atomic** chunks.
    Non-table prose is split recursively at the configured size.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _segment(self, text: str) -> list[tuple[str, bool]]:
        """
        Break a document into alternating (prose, is_table) segments.
        A table segment is a contiguous run of lines that look like Markdown
        table rows (start with |).
        """
        segments: list[tuple[str, bool]] = []
        lines = text.splitlines(keepends=True)
        current_lines: list[str] = []
        current_is_table: bool | None = None

        def flush():
            if current_lines:
                seg_text = "".join(current_lines).strip()
                if seg_text:
                    segments.append((seg_text, bool(current_is_table)))

        for line in lines:
            is_tbl = line.strip().startswith("|") and "|" in line[1:]
            if current_is_table is None:
                current_is_table = is_tbl
            if is_tbl != current_is_table:
                flush()
                current_lines = []
                current_is_table = is_tbl
            current_lines.append(line)
        flush()
        return segments

    def _split_table_rows(self, table_text: str) -> list[str]:
        """
        Split a Markdown table into per-row chunks: header + separator + one data row.
        Tables with ≤2 data rows are kept whole (not worth splitting).
        """
        lines = [l for l in table_text.splitlines() if l.strip()]
        if len(lines) < 3:
            return [table_text]
        header = lines[0]
        sep = lines[1]
        # Confirm line 2 is a separator row (only |, -, :, space)
        sep_content = sep.replace("|", "").replace("-", "").replace(":", "").replace(" ", "")
        if sep_content.strip():
            return [table_text]
        data_rows = [l for l in lines[2:] if l.strip()]
        if len(data_rows) <= 2:
            return [table_text]
        return [f"{header}\n{sep}\n{row}" for row in data_rows]

    def chunk_document(
        self,
        text: str,
        source_file: str,
        strategy_name: str = "table_aware",
    ) -> list[Chunk]:
        meta = ARTICLE_METADATA.get(source_file, {})
        segments = self._segment(text)
        all_raw: list[tuple[str, bool]] = []

        for seg_text, is_tbl in segments:
            if is_tbl:
                # Split large tables into per-row chunks for focused embeddings.
                for row_chunk in self._split_table_rows(seg_text):
                    all_raw.append((row_chunk, True))
            else:
                # Recursively split prose.
                sub = _recursive_split(seg_text, self.chunk_size, self.chunk_overlap)
                for s in sub:
                    if s.strip():
                        all_raw.append((s.strip(), False))

        chunks = []
        for i, (raw, is_tbl) in enumerate(all_raw):
            if not raw.strip():
                continue
            cid = f"{meta.get('article_id', 'UNK')}-{strategy_name}-{i:04d}"
            chunks.append(
                Chunk(
                    text=raw,
                    source_file=source_file,
                    article_id=meta.get("article_id", ""),
                    product_area=meta.get("product_area", ""),
                    last_updated=meta.get("last_updated", ""),
                    chunk_id=cid,
                    chunk_index=i,
                    is_table=is_tbl,
                    strategy=strategy_name,
                )
            )
        return chunks


# ---------------------------------------------------------------------------
# BGE Embedder
# ---------------------------------------------------------------------------

class E5Embedder:
    """
    Wrapper around BAAI/bge-base-en-v1.5.
    BGE prefix convention:
      - Queries  : long retrieval instruction prefix
      - Passages : no prefix (raw text only)
    """

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5"):
        print(f"[BGEEmbedder] Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[BGEEmbedder] Embedding dim: {self.dim}")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        return vecs.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = self.QUERY_PREFIX + query
        vec = self.model.encode([prefixed], normalize_embeddings=True)
        return vec[0].astype(np.float32)


# ---------------------------------------------------------------------------
# ChromaDB Vector Store
def _table_to_nl(text: str) -> str:
    """
    Convert a Markdown table chunk to natural-language sentences for embedding.
    Header cells become field names; each data row becomes 'Field: Value.' sentences.
    The original pipe-formatted text is preserved for display — only the embedding uses this.
    """
    lines = [l for l in text.splitlines() if l.strip()]
    if not lines or not lines[0].strip().startswith("|"):
        return text

    def parse_row(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    headers = parse_row(lines[0])
    nl_rows = []
    for line in lines[1:]:
        # skip separator rows (only dashes, colons, pipes, spaces)
        if not line.replace("|", "").replace("-", "").replace(":", "").replace(" ", "").strip():
            continue
        cells = parse_row(line)
        pairs = [
            f"{headers[i]}: {cells[i]}"
            for i in range(min(len(headers), len(cells)))
            if cells[i]
        ]
        if pairs:
            nl_rows.append(". ".join(pairs))

    return "\n".join(nl_rows) if nl_rows else text


# ---------------------------------------------------------------------------

class ChromaIndex:
    """
    ChromaDB-backed vector store with native metadata filtering.
    Uses cosine similarity (hnsw:space=cosine).
    Persists automatically to ./chroma_db.
    """

    PERSIST_DIR = "./chroma_db"

    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=self.PERSIST_DIR)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def add(self, chunks: list[Chunk], embedder) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        embed_texts = [_table_to_nl(t) if c.is_table else t for c, t in zip(chunks, texts)]
        vecs = embedder.embed_passages(embed_texts)

        metadatas = []
        for c in chunks:
            m = c.metadata_dict()
            m["is_table"] = int(m["is_table"])  # ChromaDB: bool → int
            metadatas.append(m)

        self.collection.add(
            embeddings=vecs.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=[c.chunk_id for c in chunks],
        )
        print(f"[ChromaIndex] '{self.collection_name}' — {self.collection.count()} chunks total")

    def search(
        self,
        query: str,
        embedder,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        q_vec = embedder.embed_query(query)

        where = None
        if metadata_filter:
            conditions = []
            for k, v in metadata_filter.items():
                val = int(v) if k == "is_table" else v
                conditions.append({k: {"$eq": val}})
            where = {"$and": conditions} if len(conditions) > 1 else conditions[0]

        n = min(top_k, self.collection.count())
        results = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=n,
            where=where,
        )

        retrieved = []
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            score = 1.0 - dist  # cosine distance → similarity
            chunk = Chunk(
                text=doc,
                source_file=meta["source_file"],
                article_id=meta["article_id"],
                product_area=meta["product_area"],
                last_updated=meta["last_updated"],
                chunk_id=meta["chunk_id"],
                chunk_index=int(meta["chunk_index"]),
                is_table=bool(meta["is_table"]),
                strategy=meta["strategy"],
                chunk_type=meta.get("chunk_type", "paragraph"),
                section=meta.get("section", ""),
            )
            retrieved.append(RetrievalResult(chunk=chunk, score=score, rank=i + 1))
        return retrieved


# ---------------------------------------------------------------------------
# RAG Application
# ---------------------------------------------------------------------------

class RAGApp:
    """
    End-to-end RAG pipeline.
    Uses Claude (claude-sonnet-5) for grounded answer generation.
    """

    REFUSAL_SIMILARITY_THRESHOLD = 0.67
    MODEL = "openai/gpt-4o-mini"
    _OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")

    def __init__(self, index: ChromaIndex, embedder: E5Embedder):
        self.index = index
        self.embedder = embedder
        self._client = None  # Lazy init

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=self._OPENROUTER_KEY,
                base_url="https://openrouter.ai/api/v1",
            )
        return self._client

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        return self.index.search(
            query, self.embedder, top_k=top_k, metadata_filter=metadata_filter
        )

    def _extractive_answer(self, query: str, results: list[RetrievalResult]) -> dict:
        """
        Fallback when Claude API is unavailable.
        Returns the most relevant sentence from the top chunk as a grounded answer.
        """
        top = results[0]
        sentences = re.split(r'(?<=[.!?])\s+', top.chunk.text)
        q_words = set(query.lower().split())
        best = max(sentences, key=lambda s: sum(1 for w in s.lower().split() if w in q_words), default=sentences[0])
        excerpt = best.strip()[:300]
        return {
            "answer": f"[Extractive] {excerpt}",
            "citations": [
                {
                    "article_id": top.chunk.article_id,
                    "source_file": top.chunk.source_file,
                    "chunk_id": top.chunk.chunk_id,
                    "excerpt": excerpt[:80],
                }
            ],
            "refused": False,
        }

    def _call_llm(self, query: str, results: list[RetrievalResult]) -> dict:
        """Call OpenRouter and parse citations. No threshold check — caller decides."""
        if not self._OPENROUTER_KEY:
            print("    [WARNING] No API key — using extractive fallback.")
            return self._extractive_answer(query, results)

        context_parts = []
        for r in results:
            c = r.chunk
            context_parts.append(
                f"[SOURCE: {c.article_id} | {c.source_file} | chunk {c.chunk_index}]\n{c.text}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "You are a precise, grounded assistant. Answer ONLY using the provided context. "
            "If the context does not contain sufficient information to answer the question, "
            "respond with exactly: 'INSUFFICIENT_CONTEXT'. "
            "After your answer, list every source you used on a new line starting with 'CITED: ' "
            "followed by the article_id and a brief excerpt (max 20 words)."
        )

        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.MODEL,
                max_tokens=1024,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n\n{context}\n\nQuestion: {query}"},
                ],
            )
            raw = response.choices[0].message.content.strip()
        except Exception as e:
            print(f"    [WARNING] API error ({e}) — using extractive fallback.")
            return self._extractive_answer(query, results)

        if "INSUFFICIENT_CONTEXT" in raw:
            return {
                "answer": "I'm sorry, but I cannot find a reliable answer in the available documentation.",
                "citations": [],
                "refused": True,
            }

        answer_lines, citation_lines = [], []
        for line in raw.splitlines():
            if line.startswith("CITED: "):
                citation_lines.append(line[7:])
            else:
                answer_lines.append(line)

        citations = []
        for cl in citation_lines:
            cited_chunk = next(
                (r.chunk for r in results if r.chunk.article_id in cl), None
            )
            if cited_chunk:
                citations.append({
                    "article_id": cited_chunk.article_id,
                    "source_file": cited_chunk.source_file,
                    "chunk_id": cited_chunk.chunk_id,
                    "excerpt": cl,
                })

        return {
            "answer": "\n".join(answer_lines).strip(),
            "citations": citations,
            "refused": False,
        }

    def generate_answer(
        self, query: str, results: list[RetrievalResult]
    ) -> dict:
        """Threshold check then LLM call."""
        if not results:
            return {
                "answer": "I don't have enough information to answer that question.",
                "citations": [],
                "refused": True,
            }
        max_score = max(r.score for r in results)
        if max_score < self.REFUSAL_SIMILARITY_THRESHOLD:
            return {
                "answer": (
                    "I'm sorry, I cannot answer that question based on the available "
                    "documentation. The question appears to be outside the scope of the "
                    "help articles I have access to."
                ),
                "citations": [],
                "refused": True,
            }
        return self._call_llm(query, results)

    def answer_or_refuse(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> dict:
        results = self.retrieve(query, top_k=top_k, metadata_filter=metadata_filter)
        response = self.generate_answer(query, results)
        response["retrieved_chunks"] = [
            {
                "rank": r.rank,
                "score": round(r.vector_score if r.vector_score > 0 else r.score, 4),
                "article_id": r.chunk.article_id,
                "chunk_id": r.chunk.chunk_id,
                "product_area": r.chunk.product_area,
                "is_table": r.chunk.is_table,
                "chunk_type": r.chunk.chunk_type,
                "section": r.chunk.section,
                "text_preview": r.chunk.text[:120].replace("\n", " ") + "...",
            }
            for r in results
        ]
        return response


# ---------------------------------------------------------------------------
# Document Loader
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}


def _extract_text(path: Path) -> str:
    """Extract plain text from a file based on its extension."""
    ext = path.suffix.lower()

    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8")

    if ext == ".pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(str(path))
            return "\n\n".join(
                page.extract_text() or "" for page in reader.pages
            ).strip()
        except ImportError:
            raise ImportError(
                "pypdf is required to read PDF files. "
                "Install it with: pip install pypdf"
            )

    if ext == ".docx":
        try:
            import docx
            doc = docx.Document(str(path))
            return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            raise ImportError(
                "python-docx is required to read DOCX files. "
                "Install it with: pip install python-docx"
            )

    raise ValueError(f"Unsupported file type: {ext}")


def load_articles(articles_dir: str = "articles") -> list[tuple[str, str]]:
    """Load all supported documents (.md, .txt, .pdf, .docx) from the directory."""
    docs = []
    all_files = sorted(
        p for p in Path(articles_dir).iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    for path in all_files:
        try:
            text = _extract_text(path)
            if not text.strip():
                print(f"[Loader] Skipped (empty): {path.name}")
                continue
            docs.append((path.name, text))
            print(f"[Loader] Loaded: {path.name} ({len(text):,} chars)")
        except Exception as e:
            print(f"[Loader] ERROR loading {path.name}: {e}")
    return docs


# ---------------------------------------------------------------------------
# Index Builder
# ---------------------------------------------------------------------------

def build_index(
    docs: list[tuple[str, str]],
    chunker,
    embedder: E5Embedder,
    strategy_name: str,
    collection_name: str,
) -> ChromaIndex:
    idx = ChromaIndex(collection_name)
    if idx.count() > 0:
        print(f"[ChromaIndex] '{collection_name}' already has {idx.count()} chunks — skipping build.")
        return idx

    all_chunks: list[Chunk] = []
    for filename, text in docs:
        chunks = chunker.chunk_document(text, filename, strategy_name)
        all_chunks.extend(chunks)
        print(f"  {filename}: {len(chunks)} chunks")

    idx.add(all_chunks, embedder)
    return idx


# ---------------------------------------------------------------------------
# Model 2 — Structure-Aware Chunker
# ---------------------------------------------------------------------------

class StructureAwareChunker:
    """
    Detects document structure line-by-line:
      heading   → lines starting with #
      table     → Markdown | rows (kept atomic)
      list      → lines starting with -, *, or digit.
      paragraph → everything else
    Headings are their own chunks; their text is stored in 'section'
    metadata of subsequent chunks for context.
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @staticmethod
    def _line_type(line: str) -> str:
        s = line.strip()
        if s.startswith("#"):
            return "heading"
        if s.startswith("|") and "|" in s[1:]:
            return "table"
        if re.match(r"^(\s*[-*•]|\s*\d+[.)]\s)", s):
            return "list"
        return "paragraph"

    def _split_table_rows(self, table_text: str) -> list[str]:
        """Split a Markdown table into per-row chunks (header + separator + one data row).
        Tables with ≤2 data rows are kept whole."""
        lines = [l for l in table_text.splitlines() if l.strip()]
        if len(lines) < 3:
            return [table_text]
        header, sep = lines[0], lines[1]
        if sep.replace("|", "").replace("-", "").replace(":", "").replace(" ", "").strip():
            return [table_text]
        data_rows = [l for l in lines[2:] if l.strip()]
        if len(data_rows) <= 2:
            return [table_text]
        return [f"{header}\n{sep}\n{row}" for row in data_rows]

    def _segment(self, text: str) -> list[tuple[str, str]]:
        """Split document into (text, type) segments."""
        segments: list[tuple[str, str]] = []
        lines = text.splitlines(keepends=True)
        current_lines: list[str] = []
        current_type: str | None = None

        def flush():
            if current_lines:
                seg = "".join(current_lines).strip()
                if seg:
                    segments.append((seg, current_type))  # type: ignore[arg-type]

        for line in lines:
            lt = self._line_type(line)
            if current_type is None:
                current_type = lt
            if lt != current_type:
                flush()
                current_lines, current_type = [], lt
            current_lines.append(line)
        flush()
        return segments

    def chunk_document(
        self, text: str, source_file: str, strategy_name: str = "structure_aware"
    ) -> list[Chunk]:
        meta = ARTICLE_METADATA.get(source_file, {})
        segments = self._segment(text)
        all_raw: list[tuple[str, str, str]] = []  # (text, chunk_type, section)
        current_section = ""

        for seg_text, seg_type in segments:
            if seg_type == "heading":
                current_section = re.sub(r"^#+\s*", "", seg_text.splitlines()[0]).strip()
                all_raw.append((seg_text, "heading", current_section))
            elif seg_type == "table":
                for row_chunk in self._split_table_rows(seg_text):
                    all_raw.append((row_chunk, "table", current_section))
            else:
                for s in _recursive_split(seg_text, self.chunk_size, self.chunk_overlap):
                    if s.strip():
                        all_raw.append((s.strip(), seg_type, current_section))

        chunks: list[Chunk] = []
        for i, (raw, ctype, section) in enumerate(all_raw):
            if not raw.strip():
                continue
            cid = f"{meta.get('article_id', 'UNK')}-{strategy_name}-{i:04d}"
            chunks.append(Chunk(
                text=raw,
                source_file=source_file,
                article_id=meta.get("article_id", ""),
                product_area=meta.get("product_area", ""),
                last_updated=meta.get("last_updated", ""),
                chunk_id=cid,
                chunk_index=i,
                is_table=(ctype == "table"),
                strategy=strategy_name,
                chunk_type=ctype,
                section=section,
            ))
        return chunks


# ---------------------------------------------------------------------------
# Model 2 — BGE-M3 Embedder
# ---------------------------------------------------------------------------

class BGEM3Embedder:
    """BAAI/bge-m3 — multilingual, stronger retrieval than bge-base-en-v1.5."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        print(f"[BGEM3Embedder] Loading {model_name} (may take a moment) ...")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[BGEM3Embedder] Embedding dim: {self.dim}")

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.model.encode(
            [self.QUERY_PREFIX + query], normalize_embeddings=True
        )[0].astype(np.float32)


# ---------------------------------------------------------------------------
# Model 2 — BM25 Retriever
# ---------------------------------------------------------------------------

class BM25Retriever:
    """Keyword search using BM25Okapi over chunk texts."""

    def __init__(self, chunks: list[Chunk]):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("rank_bm25 required: pip install rank-bm25")
        tokenized = [c.text.lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)
        self.chunks = chunks

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        scores = self.bm25.get_scores(query.lower().split())
        indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in indices if scores[i] > 0]


# ---------------------------------------------------------------------------
# Model 2 — Retrieval helpers: filter, RRF, MMR
# ---------------------------------------------------------------------------

def _chunk_matches_filter(chunk: Chunk, metadata_filter: dict) -> bool:
    return all(getattr(chunk, k, None) == v for k, v in metadata_filter.items())


def rrf_fusion(
    bm25_results: list[tuple[Chunk, float]],
    vector_results: list[RetrievalResult],
    k: int = 60,
) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion: merges BM25 and vector rankings."""
    scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}

    for rank, (chunk, _) in enumerate(bm25_results):
        cid = chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[cid] = chunk

    for rank, result in enumerate(vector_results):
        cid = result.chunk.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[cid] = result.chunk

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [(chunk_map[cid], scores[cid]) for cid in sorted_ids]


# ---------------------------------------------------------------------------
# Model 2 — Advanced RAG Application
# ---------------------------------------------------------------------------

class AdvancedRAGApp(RAGApp):
    """
    Model 2 pipeline:
      BM25 + vector hybrid → RRF fusion (top-10) → top-K → LLM answer
    Refusal uses the raw vector cosine similarity.
    """

    def __init__(
        self,
        index: ChromaIndex,
        embedder: BGEM3Embedder,
        bm25: BM25Retriever,
    ):
        super().__init__(index, embedder)
        self.bm25 = bm25
        self._max_vector_score: float = 0.0

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: Optional[dict] = None,
    ) -> list[RetrievalResult]:
        # 1. BM25 (top-10)
        bm25_raw = self.bm25.search(query, top_k=10)
        if metadata_filter:
            bm25_raw = [
                (c, s) for c, s in bm25_raw
                if _chunk_matches_filter(c, metadata_filter)
            ]

        # 2. Vector search (top-10, cosine similarity)
        vec_results = self.index.search(
            query, self.embedder, top_k=10, metadata_filter=metadata_filter
        )
        self._max_vector_score = max((r.score for r in vec_results), default=0.0)
        vec_score_map = {r.chunk.chunk_id: r.score for r in vec_results}

        # 3. RRF fusion → top_k
        fused = rrf_fusion(bm25_raw, vec_results)[:top_k]

        return [
            RetrievalResult(
                chunk=chunk,
                score=score,
                rank=i + 1,
                vector_score=vec_score_map.get(chunk.chunk_id, 0.0),
            )
            for i, (chunk, score) in enumerate(fused)
        ]

    def generate_answer(self, query: str, results: list[RetrievalResult]) -> dict:
        # Primary gate: vector cosine similarity
        if self._max_vector_score >= self.REFUSAL_SIMILARITY_THRESHOLD:
            return self._call_llm(query, results)

        # Secondary gate: if top chunk was confirmed by BOTH BM25 and vector
        # (RRF score > 1.5 * single-source contribution) AND vector is not
        # completely off-topic (>= 0.50), trust the hybrid signal.
        _single_rrf = 1.0 / (60 + 1)  # k=60, rank=0
        if (results
                and results[0].score > 1.5 * _single_rrf
                and self._max_vector_score >= 0.50):
            return self._call_llm(query, results)

        return {
            "answer": (
                "I'm sorry, I cannot answer that question based on the available "
                "documentation. The question appears to be outside the scope of the "
                "help articles I have access to."
            ),
            "citations": [],
            "refused": True,
        }


# ---------------------------------------------------------------------------
# Model 2 — Index + BM25 builder
# ---------------------------------------------------------------------------

def build_model2_components(
    docs: list[tuple[str, str]],
    embedder: BGEM3Embedder,
    collection_name: str = "model2_row_nl_512_50",
) -> tuple[ChromaIndex, BM25Retriever]:
    """
    Chunk all docs with StructureAwareChunker.
    Load/build the ChromaDB vector index.
    Always build BM25 in-memory from fresh chunks.
    """
    chunker = StructureAwareChunker(chunk_size=512, chunk_overlap=50)
    all_chunks: list[Chunk] = []
    for filename, text in docs:
        chunks = chunker.chunk_document(text, filename)
        all_chunks.extend(chunks)
        print(f"  {filename}: {len(chunks)} chunks")

    idx = ChromaIndex(collection_name)
    if idx.count() == 0:
        print(f"  Building vector index '{collection_name}' ...")
        idx.add(all_chunks, embedder)
    else:
        print(f"  Loaded '{collection_name}' from ChromaDB ({idx.count()} chunks)")

    bm25 = BM25Retriever(all_chunks)
    print(f"  BM25 index built over {len(all_chunks)} chunks.")
    return idx, bm25


# ---------------------------------------------------------------------------
# Quick demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    docs = load_articles("articles")
    embedder = E5Embedder()

    # --- Table-aware index (Model 1) ---
    tbl_chunker = TableAwareChunker(chunk_size=512, chunk_overlap=50)
    print("\n=== Building Table-Aware Index ===")
    tbl_idx = build_index(docs, tbl_chunker, embedder, "table_aware", "table_aware_512_50")

    # Quick smoke test
    app = RAGApp(tbl_idx, embedder)
    result = app.answer_or_refuse("What is the resolution for Error Code 503?", top_k=3)
    print("\n--- Smoke Test ---")
    print("Answer:", result["answer"][:300])
    print("Citations:", result["citations"])
