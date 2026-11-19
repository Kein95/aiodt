"""FastAPI dependency providers (DI). Used by routers via Depends(...)."""
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from app.core.retrieval_deps import RetrievalDeps
from app.core.settings import Settings, get_settings

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_retrieval_deps(request: Request) -> RetrievalDeps:
    """Return the RetrievalDeps bundle built at startup (app.core.lifespan).

    503 if startup could not construct it (e.g. a leaf module failed to import) —
    keeps the failure explicit at the request boundary instead of a 500.
    """
    deps = getattr(request.app.state, "retrieval_deps", None)
    if deps is None:
        raise HTTPException(status_code=503, detail="retrieval backend not initialized")
    return deps


RetrievalDepsDep = Annotated[RetrievalDeps, Depends(get_retrieval_deps)]
