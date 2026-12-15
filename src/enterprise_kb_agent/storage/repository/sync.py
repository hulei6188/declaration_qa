"""源事件、索引任务和轮询游标在同一 PostgreSQL 事务内提交。"""

from __future__ import annotations

from contextlib import contextmanager

from sqlalchemy import text

from enterprise_kb_agent.indexing.changes import fingerprint
from enterprise_kb_agent.indexing.sync.events import ChangePage, DocumentChange
from enterprise_kb_agent.storage.repository.base import EngineBackedRepository
from enterprise_kb_agent.storage.repository.jobs import insert_index_job, update_draft_index_status


class RevisionConflict(ValueError):
    """上游使用同一个源版本发送了不同的快照。"""


class SyncRepository(EngineBackedRepository):
    def accept(self, change: DocumentChange) -> bool:
        with self.engine.begin() as connection:
            return self._insert(connection, change)

    @staticmethod
    def _insert(connection, change: DocumentChange) -> bool:
        job_id = change.job_id
        digest = fingerprint(change.model_dump(mode="json"))
        inserted = insert_index_job(
            connection, job_uid=job_id, job_type="document_delete" if change.operation == "delete" else "document_index",
            payload=change.job_payload(), revision=change.revision, event_hash=digest,
        )
        if not inserted:
            previous = connection.execute(text("""
                SELECT event_hash FROM declaration_qa.knowledge_sync_events WHERE job_uid = :job
            """), {"job": job_id}).scalar_one()
            if previous != digest:
                raise RevisionConflict(f"同一版本的快照不一致，请增加 revision ({job_id})")
            return False
        return True

    def cursor(self, feed: str) -> str:
        with self.engine.connect() as connection:
            return connection.execute(text("""
                SELECT cursor_value FROM declaration_qa.knowledge_sync_cursors WHERE feed = :feed
            """), {"feed": feed}).scalar_one_or_none() or ""

    def cursors_by_prefix(self, prefix: str) -> dict[str, str]:
        """批量读取同一站点的页面游标，返回去除命名空间后的页面 ID。"""
        with self.engine.connect() as connection:
            rows = connection.execute(text("""
                SELECT feed, cursor_value FROM declaration_qa.knowledge_sync_cursors
                WHERE starts_with(feed, :prefix)
            """), {"prefix": prefix})
            return {feed[len(prefix):]: cursor for feed, cursor in rows}

    def accept_page(self, feed: str, expected: str, page: ChangePage) -> int | None:
        """页面与游标一并提交。另一实例已推进时丢弃旧页。"""
        with self.engine.begin() as connection:
            connection.execute(text("""
                INSERT INTO declaration_qa.knowledge_sync_cursors (feed) VALUES (:feed) ON CONFLICT DO NOTHING
            """), {"feed": feed})
            updated = connection.execute(text("""
                UPDATE declaration_qa.knowledge_sync_cursors
                SET cursor_value = :value, updated_at = CURRENT_TIMESTAMP
                WHERE feed = :feed AND cursor_value = :expected RETURNING feed
            """), {"feed": feed, "expected": expected, "value": page.next_cursor}).scalar_one_or_none()
            if not updated:
                return None
            # 不同变更源可能同时补拉相同事件，固定插入顺序避免交叉等待。
            return sum(self._insert(connection, event) for event in sorted(page.events, key=lambda item: item.job_id))

    def notify_confluence(self, site_prefix: str, page_id: str) -> int:
        """同一页面只需回查一次。回查期间的新通知也会重新变为可领取。"""
        with self.engine.begin() as connection:
            return connection.execute(text("""
                INSERT INTO declaration_qa.confluence_webhook_inbox (site_prefix, page_id)
                VALUES (:site, :page)
                ON CONFLICT (site_prefix, page_id) DO UPDATE
                SET notice_id = EXCLUDED.notice_id, ready_at = EXCLUDED.ready_at
                RETURNING notice_id
            """), {"site": site_prefix, "page": page_id}).scalar_one()

    def claim_confluence(self, site_prefix: str) -> tuple[int, str] | None:
        """短事务领取，外部 HTTP 调用不占用数据库连接。失败或进程退出后租期届满可重试。"""
        with self.engine.begin() as connection:
            row = connection.execute(text("""
                WITH due AS (
                    SELECT notice_id FROM declaration_qa.confluence_webhook_inbox
                    WHERE site_prefix = :site AND ready_at <= CURRENT_TIMESTAMP
                    ORDER BY ready_at, notice_id LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE declaration_qa.confluence_webhook_inbox AS i
                SET ready_at = CURRENT_TIMESTAMP + interval '5 minutes'
                FROM due WHERE i.notice_id = due.notice_id RETURNING i.notice_id, i.page_id
            """), {"site": site_prefix}).one_or_none()
            return (row.notice_id, row.page_id) if row else None

    def complete_confluence(self, notice_id: int) -> None:
        with self.engine.begin() as connection:
            connection.execute(text("""
                DELETE FROM declaration_qa.confluence_webhook_inbox WHERE notice_id = :notice
            """), {"notice": notice_id})

    def claim(self) -> str | None:
        """短事务领取一条待发消息。中途退出或消息未消费时，租期结束后可再次投递。"""
        with self.engine.begin() as connection:
            return connection.execute(text("""
                WITH due AS (
                    SELECT job_uid FROM declaration_qa.knowledge_sync_events
                    WHERE ready_at <= CURRENT_TIMESTAMP AND (lease_until IS NULL OR lease_until <= CURRENT_TIMESTAMP)
                    ORDER BY ready_at, job_uid LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE declaration_qa.knowledge_sync_events e
                SET lease_until = CURRENT_TIMESTAMP + interval '5 minutes',
                    dispatch_attempts = dispatch_attempts + 1, dispatch_error = ''
                FROM due WHERE e.job_uid = due.job_uid RETURNING e.job_uid
            """)).scalar_one_or_none()

    def send_failed(self, job_id: str, error: str) -> None:
        with self.engine.begin() as connection:
            connection.execute(text("""
                UPDATE declaration_qa.knowledge_sync_events
                SET lease_until = CURRENT_TIMESTAMP + interval '10 seconds', dispatch_error = :error
                WHERE job_uid = :job AND ready_at IS NOT NULL
            """), {"job": job_id, "error": error})

    @contextmanager
    def delivery(self, job_id: str):
        """锁住投递记录和文档版本组。重复投递或未到重试时间的消息无需执行。"""
        with self.engine.begin() as connection:
            event = connection.execute(text("""
                SELECT e.document_uid, e.revision, j.id, j.job_type
                FROM declaration_qa.knowledge_sync_events e
                JOIN declaration_qa.index_jobs j USING (job_uid)
                WHERE e.job_uid = :job AND e.ready_at <= CURRENT_TIMESTAMP
                FOR NO KEY UPDATE OF e SKIP LOCKED
            """), {"job": job_id}).mappings().first()
            if event is None:
                yield None
                return

            # 全量重建独占两整数键的锁，增量任务共享该锁，再按文档拿单整数键的锁。
            acquired = connection.execute(text("""
                SELECT CASE WHEN :rebuild THEN pg_try_advisory_xact_lock(7813, 1)
                       ELSE pg_try_advisory_xact_lock_shared(7813, 1) END
                   AND pg_try_advisory_xact_lock(hashtextextended(:doc, 0))
            """), {"rebuild": event["job_type"] == "knowledge_base_reindex", "doc": event["document_uid"]}).scalar_one()
            if not acquired or self._waiting_for_predecessor(connection, event):
                Delivery(connection, job_id, False).schedule(10)
                yield None
                return

            superseded = False
            if event["revision"] is not None:
                superseded = connection.execute(text("""
                    SELECT EXISTS (SELECT 1 FROM declaration_qa.knowledge_sync_events
                                   WHERE document_uid = :doc AND revision > :revision)
                """), {"doc": event["document_uid"], "revision": event["revision"]}).scalar_one()
            yield Delivery(connection, job_id, superseded)

    @staticmethod
    def _waiting_for_predecessor(connection, event) -> bool:
        # 两个源快照之间只看 revision。管理操作可能只修改一个字段，须按提交顺序应用。
        return connection.execute(text("""
            SELECT EXISTS (
                SELECT 1 FROM declaration_qa.knowledge_sync_events e
                JOIN declaration_qa.index_jobs j USING (job_uid)
                WHERE e.document_uid = :doc AND e.ready_at IS NOT NULL AND j.id < :id
                  AND (:management OR e.revision IS NULL)
            )
        """), {"doc": event["document_uid"], "id": event["id"], "management": event["revision"] is None}).scalar_one()

    def retry(self, job_id: str) -> bool:
        """仅重启已停止投递的失败任务，避免覆盖仍在提交的消费结果。"""
        with self.engine.begin() as connection:
            event = connection.execute(text("""
                SELECT e.document_uid, e.revision, j.id
                FROM declaration_qa.knowledge_sync_events e JOIN declaration_qa.index_jobs j USING (job_uid)
                WHERE e.job_uid = :job AND e.ready_at IS NULL AND j.status = 'failed'
                FOR NO KEY UPDATE OF e SKIP LOCKED
            """), {"job": job_id}).mappings().first()
            if not event or not connection.execute(text("""
                SELECT pg_try_advisory_xact_lock(hashtextextended(:doc, 0))
            """), {"doc": event["document_uid"]}).scalar_one():
                return False
            if event["revision"] is None and connection.execute(text("""
                SELECT EXISTS (
                    SELECT 1 FROM declaration_qa.knowledge_sync_events e
                    JOIN declaration_qa.index_jobs j USING (job_uid)
                    WHERE e.document_uid = :doc AND e.revision IS NULL AND j.id > :id AND j.status = 'succeeded'
                )
            """), {"doc": event["document_uid"], "id": event["id"]}).scalar_one():
                return False
            updated = connection.execute(text("""
                UPDATE declaration_qa.index_jobs SET status = 'pending', progress = 0,
                    message = '等待重新同步', error_message = '', completed_at = NULL, updated_at = CURRENT_TIMESTAMP,
                    payload = jsonb_set(payload, '{retry}', coalesce(payload->'retry', '{}'::jsonb)
                        || jsonb_build_object('attempts', 0, 'dead_letter', false,
                           'manual_retries', coalesce((payload->'retry'->>'manual_retries')::integer, 0) + 1))
                WHERE job_uid = :job AND status = 'failed'
                RETURNING payload->>'evaluation_candidate_id' AS candidate_id
            """), {"job": job_id}).mappings().first()
            if updated is None:
                return False
            if updated["candidate_id"]:
                update_draft_index_status(connection, updated["candidate_id"], job_id, "pending")
            Delivery(connection, job_id, False).schedule(0)
            return True


class Delivery:
    def __init__(self, connection, job_id: str, superseded: bool):
        self.connection = connection
        self.job_id = job_id
        self.superseded = superseded

    def schedule(self, delay: int | None) -> None:
        """NULL 表示停止投递，包括成功、已过期以及等待人工重试的任务。"""
        self.connection.execute(text("""
            UPDATE declaration_qa.knowledge_sync_events
            SET ready_at = clock_timestamp() + CAST(:delay AS integer) * interval '1 second',
                lease_until = NULL, dispatch_error = '' WHERE job_uid = :job
        """), {"job": self.job_id, "delay": delay})
