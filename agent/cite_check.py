"""Flag citations outside the available document set without rewriting predictions."""
from __future__ import annotations


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {doc_id.split("@", 1)[0] for doc_id in allowed_ids}
    ungrounded = [
        citation
        for citation in answer.citations
        if not corpus.exists(citation)
        or (citation not in allowed_ids and citation not in allowed_base)
    ]
    return answer, {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "action": "flagged" if ungrounded else "none",
    }
