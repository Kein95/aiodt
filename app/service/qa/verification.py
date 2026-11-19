"""QA answer verification (Phase 3) — pure, no I/O.

Two devices that counter the single-frame VQA hallucination proven in-session:
  * ``majority_vote`` — given several frames' VQA answers (the same-video answer set;
    temporal t−1/t/t+1 windowing is a GT-gated refinement), take the answer they AGREE on,
    excluding confident negations. One frame's hallucination loses to the consensus.
  * ``conformal_set`` — when no single answer is confident, submit a SET of the top answers
    (VBS PraK winners submitted ~7.75 answers/query); greedily grow until it covers ``coverage``
    of the score mass, so the right answer is included even when the model is unsure.
"""
from __future__ import annotations

from app.service.qa.negation import is_nonanswer


def majority_vote(answers: list[tuple[str, float]]) -> tuple[str, float]:
    """Pick the answer multiple frames agree on. ``answers`` = (text, confidence) per frame.

    Negations are excluded unless EVERY frame negated (a genuine miss → placeholder). The
    winner is the most-agreed answer (case/space-insensitive); ties break on summed confidence.
    Returns ``(best_text, agreement)`` where agreement = matching_frames / content_frames.
    """
    content = [(a, c) for a, c in answers if a and not is_nonanswer(a)]
    if not content:
        return ("không xác định", 0.0)

    groups: dict[str, list[tuple[str, float]]] = {}
    for a, c in content:
        groups.setdefault(" ".join(a.lower().split()), []).append((a, c))

    best_key = max(groups, key=lambda k: (len(groups[k]), sum(c for _, c in groups[k])))
    reps = groups[best_key]
    best_text = max(reps, key=lambda x: x[1])[0]
    return (best_text, len(reps) / len(content))


def conformal_set(scored: list[tuple[str, float]], coverage: float = 0.8, max_set: int = 5) -> list[str]:
    """Greedily grow an answer SET (top scores) until it covers ``coverage`` of the score mass.

    ``scored`` = (answer, score). Negations dropped, duplicate answers collapsed. Returns ≥1
    answer when any content exists, capped at ``max_set``. Submit this set when no single
    answer is confident enough.
    """
    items = [(a, max(0.0, s)) for a, s in scored if a and not is_nonanswer(a)]
    if not items:
        return []
    items.sort(key=lambda x: -x[1])
    total = sum(s for _, s in items) or 1.0
    out: list[str] = []
    acc = 0.0
    for a, s in items:
        if a not in out:  # a SET — the same answer from multiple frames pools its mass, listed once
            out.append(a)
        acc += s / total
        if acc >= coverage or len(out) >= max_set:
            break
    return out


def apply_verification(
    hits: list,
    verify: bool,
    coverage: float = 0.8,
    max_set: int = 5,
    vote_min_agreement: float = 0.5,
) -> list:
    """Attach the conformal answer SET to the top hit; when ``verify``, overturn a
    single-frame top answer with the same-moment (same-video) consensus.

    Applied to already-ranked QA hits. Pure (no I/O): mutates hit ``.answer_set``
    (always) and ``.answer`` (only under ``verify``) in place, returns ``hits``.
    The overturn (if any) is applied FIRST, so ``.answer_set`` reflects the corrected
    top answer and never re-surfaces an answer the vote just rejected. Each hit exposes
    ``.answer``, ``.score``, ``.confidence``, ``.video_id``, ``.answer_set``.
    ``verify`` is opt-in until the Phase-1 GT measures the delta.
    """
    if not hits:
        return hits
    if verify:
        same_moment = [(h.answer, h.confidence) for h in hits if h.video_id == hits[0].video_id]
        consensus, agreement = majority_vote(same_moment)
        # Overturn only on a genuine majority: ``agreement > 0.5`` blocks a lone (merely
        # higher-confidence) dissenting frame from flipping a 1-vs-1 split; it must also
        # clear the tunable floor.
        if consensus and agreement > 0.5 and agreement >= vote_min_agreement and consensus != hits[0].answer:
            hits[0].answer = consensus
    hits[0].answer_set = conformal_set(
        [(h.answer, h.score) for h in hits], coverage=coverage, max_set=max_set
    )
    return hits
