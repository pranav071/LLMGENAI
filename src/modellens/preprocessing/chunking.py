from __future__ import annotations

from modellens.utils.text import split_sentences


def chunk_text(text: str, max_words: int = 120, overlap_words: int = 20) -> list[str]:
    """Sentence-aligned windows of <= max_words with ~overlap_words of trailing context."""
    sents = split_sentences(text)
    if not sents:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sents:
        n = len(s.split())
        if n > max_words:  # very long sentence: hard split
            words = s.split()
            for i in range(0, len(words), max_words - overlap_words):
                piece = " ".join(words[i : i + max_words])
                if cur:
                    chunks.append(" ".join(cur))
                    cur, cur_len = [], 0
                chunks.append(piece)
            continue
        if cur_len + n > max_words and cur:
            chunks.append(" ".join(cur))
            # overlap: keep trailing sentences up to overlap_words
            tail: list[str] = []
            tl = 0
            for prev in reversed(cur):
                pl = len(prev.split())
                if tl + pl > overlap_words:
                    break
                tail.insert(0, prev)
                tl += pl
            cur, cur_len = tail, tl
        cur.append(s)
        cur_len += n
    if cur:
        chunks.append(" ".join(cur))
    # drop chunks fully contained in the previous one (can happen with overlap)
    out: list[str] = []
    for c in chunks:
        if not out or c not in out[-1]:
            out.append(c)
    return out
