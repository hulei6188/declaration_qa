"""Serialize updates to one document/version family while allowing unrelated uploads in parallel."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock, RLock

from enterprise_kb_agent.indexing.changes import content_hash


_guard = Lock()
_locks: dict[str, tuple[RLock, int]] = {}


@contextmanager
def document_index_lock(payload: dict, settings):
    identity = str(payload.get("version_group_uid") or payload.get("base_document_id") or payload.get("document_id") or "reindex")
    key = f"knowledge-index:{content_hash(identity)}"
    if settings.index_queue_backend.strip().lower() == "rq" and settings.effective_redis_url:
        from redis import Redis

        client = Redis.from_url(settings.effective_redis_url)
        try:
            with client.lock(key, timeout=settings.index_job_timeout_seconds + 60, blocking_timeout=5):
                yield
        finally:
            client.close()
        return
    with _guard:
        lock, users = _locks.get(key, (RLock(), 0))
        _locks[key] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _guard:
            _, users = _locks[key]
            if users == 1:
                del _locks[key]
            else:
                _locks[key] = (lock, users - 1)
