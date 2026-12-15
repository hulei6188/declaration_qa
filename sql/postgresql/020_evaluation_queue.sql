BEGIN;

-- 同时作为评测任务状态和事务 outbox；正文不进入消息队列。
CREATE TABLE IF NOT EXISTS declaration_qa.eval_jobs (
    run_uid VARCHAR(80) PRIMARY KEY REFERENCES declaration_qa.eval_runs(run_uid) ON DELETE CASCADE,
    payload JSONB NOT NULL,
    ready_at TIMESTAMPTZ,
    dispatch_token VARCHAR(32),
    dispatch_until TIMESTAMPTZ,
    dispatch_attempts INTEGER NOT NULL DEFAULT 0,
    dispatch_error TEXT NOT NULL DEFAULT '',
    attempt_token VARCHAR(32),
    lease_until TIMESTAMPTZ,
    deadline_at TIMESTAMPTZ,
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL CHECK (max_attempts > 0),
    timeout_seconds INTEGER NOT NULL CHECK (timeout_seconds > 0),
    retry_interval_seconds INTEGER NOT NULL CHECK (retry_interval_seconds > 0),
    last_error TEXT NOT NULL DEFAULT '',
    dead_letter BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS ix_eval_jobs_ready ON declaration_qa.eval_jobs (ready_at, dispatch_until)
    WHERE ready_at IS NOT NULL AND attempt_token IS NULL;
CREATE INDEX IF NOT EXISTS ix_eval_jobs_lease ON declaration_qa.eval_jobs (lease_until)
    WHERE attempt_token IS NOT NULL;

COMMIT;
