"""BM25 retrieval over the business knowledge base (markdown, chunked by heading).

BM25 is deliberate: the corpus is small and full of exact business terms
(KPI names, category names), which keyword search handles well. A dense or
hybrid retriever can be swapped in behind the same `search` interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "on", "for", "is", "are", "what", "how",
         "we", "our", "do", "does", "should", "be", "by", "with", "it", "this", "that", "as", "at"}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Chunk:
    doc: str
    section: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.doc}#{self.section}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def load_chunks(folder: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(folder.glob("*.md")):
        doc = path.stem
        section, buf = "intro", []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if any(x.strip() for x in buf):
                    chunks.append(Chunk(doc, section, "\n".join(buf).strip()))
                section, buf = line[3:].strip(), [line]
            elif line.startswith("# "):
                continue
            else:
                buf.append(line)
        if any(x.strip() for x in buf):
            chunks.append(Chunk(doc, section, "\n".join(buf).strip()))
    return chunks


class KnowledgeBase:
    def __init__(self, folder: Path) -> None:
        self.chunks = load_chunks(folder)
        if not self.chunks:
            raise ValueError(f"No markdown found in {folder}")
        # Index heading + doc name + body so headings carry weight.
        corpus = [tokenize(f"{c.doc.replace('_', ' ')} {c.section} {c.section} {c.text}") for c in self.chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]
