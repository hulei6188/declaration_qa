"""索引任务状态存储。"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from sqlalchemy import JSON, bindparam, text

from enterprise_kb_agent.storage.repository.base import EngineBackedRepository


def insert_index_job(connection, *, job_uid: str, job_type: str, payload: dict[str, Any],
                     revision: int | None = None, event_hash: str | None = None) -> dict | None:
    """在调用方的事务中同时写任务和 RocketMQ 待投递记录。"""
    statement = text("""
        INSERT INTO declaration_qa.index_jobs (job_uid, job_type, status, progress, payload)
        VALUES (:job_uid, :job_type, 'pending', 0, :payload)
        ON CONFLICT (job_uid) DO NOTHING RETURNING *
    """).bindparams(bindparam("payload", type_=JSON))
    row = connection.execute(statement, {
        "job_uid": job_uid, "job_type": job_type, "payload": payload,
    }).mappings().first()
    if row is None:
        return None
    connection.execute(text("""
        INSERT INTO declaration_qa.knowledge_sync_events (job_uid, document_uid, revision, event_hash)
        VALUES (:job, :doc, :revision, :digest)
    """), {
        "job": job_uid, "doc": payload.get("version_group_uid") or payload.get("document_id") or "reindex",
        "revision": revision, "digest": event_hash,
    })
    return dict(row)


class IndexJobRepository(EngineBackedRepository):
    """索引任务创建、更新和查询仓储。"""
    def create_index_job(self, *, job_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        with self.engine.begin() as connection:
            job = insert_index_job(connection, job_uid=uuid4().hex, job_type=job_type, payload=payload)
            if job is None:
                raise RuntimeError("索引任务 ID 冲突")
            return job

    def update_index_job(
        self,
        *,
        job_uid: str,
        status: str,
        progress: int,
        message: str = "",
        error_message: str = "",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """更新索引任务状态和进度。"""
        payload_assignment = "payload = :payload," if payload is not None else ""
        stmt = text(
            f"""
            UPDATE declaration_qa.index_jobs SET
                status = CAST(:status AS VARCHAR),
                progress = :progress,
                message = :message,
                error_message = :error_message,
                {payload_assignment}
                started_at = CASE WHEN CAST(:status AS VARCHAR) = 'running' AND started_at IS NULL THEN CURRENT_TIMESTAMP ELSE started_at END,
                completed_at = CASE WHEN CAST(:status AS VARCHAR) IN ('succeeded', 'failed', 'cancelled') THEN CURRENT_TIMESTAMP ELSE NULL END,
                updated_at = CURRENT_TIMESTAMP
            WHERE job_uid = :job_uid
            RETURNING *
            """
        )
        if payload is not None:
            stmt = stmt.bindparams(bindparam("payload", type_=JSON))
        params = {
            "job_uid": job_uid,
            "status": status,
            "progress": max(0, min(100, int(progress))),
            "message": message,
            "error_message": error_message,
        }
        if payload is not None:
            params["payload"] = payload
        with self.engine.begin() as connection:
            row = connection.execute(stmt, params).mappings().first()
            if row and (candidate_id := row["payload"].get("evaluation_candidate_id")):
                update_draft_index_status(connection, candidate_id, job_uid, status)
        if not row:
            raise ValueError("Index job not found")
        return dict(row)

    def get_index_job(self, job_uid: str) -> dict[str, Any] | None:
        """查询索引任务状态。"""
        with self.engine.begin() as connection:
            row = connection.execute(
                text("SELECT * FROM declaration_qa.index_jobs WHERE job_uid = :job_uid"),
                {"job_uid": job_uid},
            ).mappings().first()
        return dict(row) if row else None


def update_draft_index_status(connection, candidate_id: str, job_id: str, status: str) -> None:
    """索引结果与草稿状态共用事务，并且只回写提交当前任务的草稿。"""
    draft_status = {"succeeded": "published", "failed": "failed", "cancelled": "failed", "pending": "indexing"}.get(status)
    if not draft_status:
        return
    connection.execute(text("""
        UPDATE declaration_qa.eval_candidates
        SET knowledge_draft = knowledge_draft || jsonb_build_object('status', CAST(:status AS TEXT))
              || CASE WHEN CAST(:status AS TEXT) = 'published'
                      THEN jsonb_build_object('published_at', CURRENT_TIMESTAMP) ELSE '{}'::jsonb END,
            updated_at = CURRENT_TIMESTAMP
        WHERE candidate_uid = :uid AND knowledge_draft->>'job_id' = :job
    """), {"uid": candidate_id, "job": job_id, "status": draft_status})
