"""Small, dependency-free retrieval layer for the local marketing assistant.

The 13M model is too small to be treated as a factual database. This module keeps
facts outside the model, retrieves a few compact passages, and exposes simple
grounding checks that the UI can use to abstain from unsupported answers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import unicodedata
from typing import Iterable, Sequence


_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_-]*", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TRAILING_SECTIONS = re.compile(
    r"\n\s*(?:referencias|bibliograf[ií]a|enlaces externos|v[ée]ase tambi[ée]n)\s*\n",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "al", "algo", "ante", "como", "con", "contra", "cual", "cuando", "de",
    "del", "desde", "donde", "dos", "el", "ella", "en", "entre", "era", "es",
    "esa", "ese", "esta", "este", "esto", "fue", "ha", "hacia", "hasta", "hay",
    "la", "las", "lo", "los", "mas", "me", "mi", "muy", "no", "o", "para",
    "pero", "por", "porque", "que", "quien", "se", "ser", "si", "sin", "sobre",
    "son", "su", "sus", "tambien", "te", "tiene", "un", "una", "uno", "y", "ya",
    "como", "cuales", "cual", "hacer", "puedo", "quiero",
}
_MARKETING_PHRASES = {
    "analitica web", "anuncio", "audiencia", "automatizacion", "branding",
    "buyer persona", "campana", "cliente", "comercio electronico", "contenido",
    "conversion", "copywriting", "email marketing", "embudo", "engagement",
    "experiencia del cliente", "facebook", "fidelizacion", "google ads", "instagram",
    "investigacion de mercados", "lead", "linkedin", "marca", "marketing",
    "mercadeo", "mercadotecnia", "mercado objetivo", "meta ads", "newsletter",
    "posicionamiento", "precio", "producto", "promocion", "publicidad", "redes sociales",
    "retorno de inversion", "roi",
    "segmentacion", "sem", "seo", "tasa de clics", "tiktok", "tienda online", "ventas",
}


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKD", text.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in _WORD_RE.findall(normalize_text(text))
        if len(token) > 1 and token not in _STOPWORDS
    ]


def is_marketing_query(text: str) -> bool:
    normalized = f" {normalize_text(text)} "
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", normalized) for term in _MARKETING_PHRASES)


@dataclass(frozen=True)
class KnowledgeChunk:
    id: str
    title: str
    text: str
    source: str
    source_url: str


@dataclass(frozen=True)
class SearchResult:
    chunk: KnowledgeChunk
    score: float
    coverage: float


def _chunk_words(words: Sequence[str], max_words: int, overlap_words: int) -> Iterable[list[str]]:
    step = max(1, max_words - overlap_words)
    for start in range(0, len(words), step):
        chunk = list(words[start : start + max_words])
        if chunk:
            yield chunk
        if start + max_words >= len(words):
            break


def chunks_from_document(
    document: dict,
    *,
    max_words: int = 140,
    overlap_words: int = 24,
    min_words: int = 35,
) -> list[KnowledgeChunk]:
    text = str(document.get("text") or "").strip()
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e\ufeff]", "", text)
    if not text:
        return []
    text = _TRAILING_SECTIONS.split(text, maxsplit=1)[0]
    title = str(document.get("title") or "Documento sin título").strip()
    source = str(document.get("source") or "Fuente local").strip()
    source_url = str(document.get("source_url") or "").strip()
    document_id = str(document.get("id") or normalize_text(title).replace(" ", "-"))

    chunks: list[KnowledgeChunk] = []
    pending: list[str] = []
    chunk_index = 0

    def emit(words: list[str]) -> None:
        nonlocal chunk_index
        if len(words) < min_words:
            return
        chunks.append(
            KnowledgeChunk(
                id=f"{document_id}:{chunk_index}",
                title=title,
                text=" ".join(words).strip(),
                source=source,
                source_url=source_url,
            )
        )
        chunk_index += 1

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n|\n(?=[A-ZÁÉÍÓÚÑ])", text) if part.strip()]
    for paragraph in paragraphs:
        words = paragraph.split()
        if len(words) > max_words:
            if pending:
                emit(pending)
                pending = []
            for piece in _chunk_words(words, max_words, overlap_words):
                emit(piece)
            continue
        if len(pending) + len(words) > max_words:
            emit(pending)
            pending = pending[-overlap_words:] if overlap_words else []
        pending.extend(words)
    emit(pending)
    return chunks


def build_knowledge_file(
    inputs: Sequence[str | Path],
    output: str | Path,
    *,
    max_words: int = 140,
    overlap_words: int = 24,
) -> int:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as destination:
        for input_path in inputs:
            with Path(input_path).open("r", encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    document = json.loads(line)
                    for chunk in chunks_from_document(
                        document,
                        max_words=max_words,
                        overlap_words=overlap_words,
                    ):
                        destination.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                        count += 1
    return count


class MarketingKnowledgeBase:
    """In-memory BM25 index over a compact local JSONL knowledge file."""

    def __init__(self, chunks: Sequence[KnowledgeChunk]) -> None:
        if not chunks:
            raise ValueError("The marketing knowledge base is empty.")
        self.chunks = list(chunks)
        self._tokens = [tokenize(f"{chunk.title} {chunk.text}") for chunk in self.chunks]
        self._title_tokens = [set(tokenize(chunk.title)) for chunk in self.chunks]
        self._counts = [Counter(tokens) for tokens in self._tokens]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = sum(self._lengths) / len(self._lengths)
        document_frequency: Counter[str] = Counter()
        for tokens in self._tokens:
            document_frequency.update(set(tokens))
        total = len(self.chunks)
        self._idf = {
            term: math.log(1.0 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    @classmethod
    def from_jsonl(cls, path: str | Path) -> "MarketingKnowledgeBase":
        chunks: list[KnowledgeChunk] = []
        with Path(path).open("r", encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    chunks.append(KnowledgeChunk(**json.loads(line)))
        return cls(chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        min_score: float = 1.25,
        min_coverage: float = 0.45,
    ) -> list[SearchResult]:
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []
        k1, b = 1.2, 0.75
        candidates: list[SearchResult] = []
        for index, counts in enumerate(self._counts):
            score = 0.0
            matched = 0
            for term in query_terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                matched += 1
                norm = frequency + k1 * (
                    1.0 - b + b * self._lengths[index] / max(self._average_length, 1.0)
                )
                score += self._idf.get(term, 0.0) * frequency * (k1 + 1.0) / norm
                if term in self._title_tokens[index]:
                    score += self._idf.get(term, 0.0) * 1.5
            coverage = matched / len(query_terms)
            if score >= min_score and coverage >= min_coverage:
                candidates.append(SearchResult(self.chunks[index], score, coverage))
        candidates.sort(key=lambda result: (result.score, result.coverage), reverse=True)
        return candidates[:top_k]


def build_grounded_prompt(question: str, results: Sequence[SearchResult], *, max_chars: int = 5600) -> str:
    passages: list[str] = []
    used = 0
    for index, result in enumerate(results, start=1):
        passage = f"[Fuente {index}: {result.chunk.title}]\n{result.chunk.text}"
        if passages and used + len(passage) > max_chars:
            break
        passages.append(passage)
        used += len(passage)
    evidence = "\n\n".join(passages)
    return (
        "Asistente de marketing digital en español. Responde únicamente con la evidencia "
        "incluida abajo. No inventes cifras, ejemplos, marcas ni hechos. Si la evidencia no "
        "responde la pregunta, escribe exactamente: No tengo información suficiente en mis fuentes.\n\n"
        f"EVIDENCIA:\n{evidence}\n\n"
        f"PREGUNTA: {question.strip()}\n"
        "RESPUESTA BREVE Y PRÁCTICA:"
    )


def extractive_answer(question: str, results: Sequence[SearchResult], *, max_sentences: int = 3) -> str:
    """Return a deterministic evidence-only fallback when generation is unsupported."""
    query_terms = set(tokenize(question))
    ranked: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    for result in results:
        for sentence in _SENTENCE_RE.split(result.chunk.text):
            sentence = sentence.strip()
            sentence_tokens = set(tokenize(sentence))
            if len(sentence.split()) < 6 or not sentence_tokens:
                continue
            normalized = normalize_text(sentence)
            if normalized in seen:
                continue
            seen.add(normalized)
            overlap = len(query_terms & sentence_tokens) / max(1, len(query_terms))
            ranked.append((overlap + result.score * 0.03, sentence, result.chunk.title))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = ranked[:max_sentences]
    if not selected:
        return "No tengo información suficiente en mis fuentes."
    answer = " ".join(sentence for _, sentence, _ in selected)
    return answer[:900].rsplit(" ", 1)[0] + ("…" if len(answer) > 900 else "")


def lexical_support(answer: str, results: Sequence[SearchResult]) -> float:
    """Fraction of meaningful answer terms present in the retrieved evidence."""
    answer_terms = set(tokenize(answer))
    if not answer_terms:
        return 0.0
    evidence_terms: set[str] = set()
    for result in results:
        evidence_terms.update(tokenize(f"{result.chunk.title} {result.chunk.text}"))
    return len(answer_terms & evidence_terms) / len(answer_terms)


def has_excessive_repetition(text: str) -> bool:
    tokens = tokenize(text)
    if len(tokens) < 12:
        return False
    trigrams = [tuple(tokens[index : index + 3]) for index in range(len(tokens) - 2)]
    trigram_diversity = len(set(trigrams)) / max(1, len(trigrams))
    most_common_share = Counter(tokens).most_common(1)[0][1] / len(tokens)
    return trigram_diversity < 0.72 or most_common_share > 0.22
