"""评测事务 outbox、短事务租约和重试；所有写入以执行令牌隔离。"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import JSON, bindparam, text

from enterprise_kb_agent.storage.repository.base import EngineBackedRepository


class EvaluationLeaseLost(RuntimeError):
    """当前执行已被回收，禁止继续写入结果。"""


def insert_evaluation_job(connection, run_id, payload, settings):
    connection.execute(text("""
        INSERT INTO declaration_qa.eval_jobs
            (run_uid, payload, ready_at, max_attempts, timeout_seconds, retry_interval_seconds)
        VALUES (:run, :payload, CURRENT_TIMESTAMP, :attempts, :timeout, :interval)
    """).bindparams(bindparam("payload", type_=JSON)), {
        "run": run_id, "payload": payload, "attempts": settings.evaluation_job_max_retries + 1,
        "timeout": settings.evaluation_job_timeout_seconds,
        "interval": settings.evaluation_job_retry_interval_seconds,
    })


def lock_evaluation_attempt(connection, run_id, token):
    row = connection.execute(text("""
        SELECT q.* FROM declaration_qa.eval_jobs q
        JOIN declaration_qa.eval_runs r USING (run_uid)
        WHERE q.run_uid = :run AND q.attempt_token = :token AND r.status = 'running'
          AND q.lease_until > clock_timestamp() AND q.deadline_at > clock_timestamp()
        FOR UPDATE OF q
    """), {"run": run_id, "token": token}).mappings().first()
    if row is None:
        raise EvaluationLeaseLost(run_id)
    return row


class EvaluationQueueRepository(EngineBackedRepository):
    def claim_dispatch(self):
        token = uuid4().hex
        with self.engine.begin() as connection:
            run_id = connection.execute(text("""
                WITH due AS (
                    SELECT q.run_uid FROM declaration_qa.eval_jobs q
                    JOIN declaration_qa.eval_runs r USING (run_uid)
                    WHERE r.status = 'queued' AND q.attempt_token IS NULL
                      AND q.ready_at <= clock_timestamp()
                      AND (q.dispatch_until IS NULL OR q.dispatch_until <= clock_timestamp())
                    ORDER BY q.ready_at, q.run_uid LIMIT 1 FOR UPDATE OF q SKIP LOCKED
                )
                UPDATE declaration_qa.eval_jobs q
                SET dispatch_token = :token, dispatch_until = clock_timestamp() + interval '60 seconds',
                    dispatch_attempts = dispatch_attempts + 1, dispatch_error = ''
                FROM due WHERE q.run_uid = due.run_uid RETURNING q.run_uid
            """), {"token": token}).scalar_one_or_none()
        return (run_id, token) if run_id else None

    def send_failed(self, run_id, token, error):
        with self.engine.begin() as connection:
            connection.execute(text("""
                UPDATE declaration_qa.eval_jobs
                SET dispatch_until = clock_timestamp() + interval '10 seconds', dispatch_error = :error
                WHERE run_uid = :run AND dispatch_token = :token AND attempt_token IS NULL
            """), {"run": run_id, "token": token, "error": error[:1000]})

    def claim(self, run_id, lease_seconds):
        with self.engine.begin() as connection:
            row = connection.execute(text("""
                SELECT q.* FROM declaration_qa.eval_jobs q
                JOIN declaration_qa.eval_runs r USING (run_uid)
                WHERE q.run_uid = :run AND r.status = 'queued' AND q.attempt_token IS NULL
                  AND q.ready_at <= clock_timestamp() AND q.attempts < q.max_attempts
                FOR UPDATE OF q SKIP LOCKED
            """), {"run": run_id}).mappings().first()
            if row is None:
                return None
            token = uuid4().hex
            connection.execute(text("""
                UPDATE declaration_qa.eval_jobs SET attempt_token = :token, attempts = attempts + 1,
                    lease_until = clock_timestamp() + :lease * interval '1 second',
                    deadline_at = clock_timestamp() + timeout_seconds * interval '1 second',
                    dispatch_token = NULL, dispatch_until = NULL, updated_at = clock_timestamp()
                WHERE run_uid = :run
            """), {"run": run_id, "token": token, "lease": lease_seconds})
            connection.execute(text("""
                UPDATE declaration_qa.eval_runs SET status = 'running', metrics = '{}', gate_result = '{}',
                    completed_at = NULL, error_message = '' WHERE run_uid = :run
            """), {"run": run_id})
            # 一次重试完整重跑；清除上次未完成的明细，分数通过外键级联删除。
            connection.execute(text("""
                DELETE FROM declaration_qa.eval_run_items
                WHERE run_id = (SELECT id FROM declaration_qa.eval_runs WHERE run_uid = :run)
            """), {"run": run_id})
            return {**dict(row), "attempt_token": token, "attempts": row["attempts"] + 1}

    def heartbeat(self, run_id, token, lease_seconds):
        with self.engine.begin() as connection:
            lock_evaluation_attempt(connection, run_id, token)
            connection.execute(text("""
                UPDATE declaration_qa.eval_jobs
                SET lease_until = LEAST(deadline_at, clock_timestamp() + :lease * interval '1 second'),
                    updated_at = clock_timestamp() WHERE run_uid = :run
            """), {"run": run_id, "lease": lease_seconds})

    def finish(self, run_id, token, result, *, retryable=False):
        with self.engine.begin() as connection:
            row = lock_evaluation_attempt(connection, run_id, token)
            self._finish(connection, row, result, retryable=retryable)

    @staticmethod
    def _finish(connection, row, result, *, retryable):
        failed = result["status"] != "succeeded"
        retry = failed and retryable and row["attempts"] < row["max_attempts"]
        delay = min(3600, row["retry_interval_seconds"] * 3 ** min(row["attempts"] - 1, 10)) if retry else None
        error = str(result.get("error_message") or "")[:1000]
        connection.execute(text("""
            UPDATE declaration_qa.eval_jobs SET ready_at = clock_timestamp() + CAST(:delay AS integer) * interval '1 second',
                attempt_token = NULL, lease_until = NULL, deadline_at = NULL,
                dispatch_token = NULL, dispatch_until = NULL, dead_letter = :dead,
                last_error = :error, updated_at = clock_timestamp() WHERE run_uid = :run
        """), {"run": row["run_uid"], "delay": delay, "dead": failed and not retry, "error": error})
        connection.execute(text("""
            UPDATE declaration_qa.eval_runs SET status = :status, metrics = :metrics,
                gate_result = :gate, error_message = :error,
                completed_at = CASE WHEN :retry THEN NULL ELSE clock_timestamp() END
            WHERE run_uid = :run
        """).bindparams(bindparam("metrics", type_=JSON), bindparam("gate", type_=JSON)), {
            "run": row["run_uid"], "status": "queued" if retry else result["status"],
            "metrics": result.get("metrics") or {}, "gate": result.get("gate_result") or {},
            "error": error, "retry": retry,
        })

    def recover_one(self):
        """回收崩溃或超时的执行；与领取/写入使用相同的行锁顺序。"""
        with self.engine.begin() as connection:
            row = connection.execute(text("""
                SELECT q.* FROM declaration_qa.eval_jobs q
                JOIN declaration_qa.eval_runs r USING (run_uid)
                WHERE q.attempt_token IS NOT NULL AND r.status = 'running'
                  AND (q.lease_until <= clock_timestamp() OR q.deadline_at <= clock_timestamp())
                ORDER BY q.lease_until LIMIT 1 FOR UPDATE OF q SKIP LOCKED
            """)).mappings().first()
            if row is None:
                return False
            self._finish(connection, row, {
                "status": "failed", "error_message": "Evaluation worker lease expired or execution timed out",
            }, retryable=True)
            return True
