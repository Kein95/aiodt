"""Object-entity filtering — thin async wrapper over ``LexicalSearcher.object_search``.

Filters the Elasticsearch ``objects`` index by OIV4 entity names. ``require_all``
selects AND (every entity must be present in a keyframe) vs OR semantics. Pure
delegation: no fusion, no diversification — the orchestrator owns those. Empty
``entities`` short-circuits to ``[]`` (no filter means no object signal), and any
store error degrades gracefully to ``[]`` so the retrieval path never crashes.
"""
from __future__ import annotations

from app.core.logger import get_logger
from app.repository.interfaces import LexicalSearcher
from app.schema.agent import RankerHit
from app.service.search import channel_health

log = get_logger(__name__)


async def object_filter(
    repo: LexicalSearcher,
    entities: list[str],
    require_all: bool = True,
    top_k: int = 300,
) -> list[RankerHit]:
    """Return keyframes matching the given object entities (AND / OR).

    Args:
        repo: lexical searcher backing the ``objects`` index.
        entities: OIV4 entity names to filter on; empty → ``[]``.
        require_all: ``True`` = every entity must match (AND); ``False`` = any (OR).
        top_k: maximum hits to return.

    Returns:
        RankerHit list in rank order; ``[]`` on no entities or store error.
    """
    if not entities:
        return []
    try:
        hits = await repo.object_search(
            entities=entities,
            require_all=require_all,
            top_k=top_k,
            source="object",
        )
    except Exception as exc:  # graceful degradation — never crash the request path
        log.warning(
            "object_filter failed",
            error=str(exc),
            n_entities=len(entities),
            require_all=require_all,
        )
        channel_health.record_error("object", exc)
        return []
    channel_health.record_ok("object", len(hits))
    return hits
