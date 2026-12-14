-- 外部知识源同步。提交任务和待投递记录共享一个事务。保留删除事件以拦截迟到的旧版本。
BEGIN;
ALTER TABLE declaration_qa.index_jobs DROP CONSTRAINT IF EXISTS index_jobs_job_type_check;
ALTER TABLE declaration_qa.index_jobs ADD CONSTRAINT index_jobs_job_type_check
    CHECK (job_type IN ('document_index', 'knowledge_base_reindex', 'document_delete', 'document_refresh'));
COMMENT ON COLUMN declaration_qa.index_jobs.job_type IS '任务类型：document_index/knowledge_base_reindex/document_delete/document_refresh';

CREATE TABLE IF NOT EXISTS declaration_qa.knowledge_sync_events (
    job_uid VARCHAR(80) PRIMARY KEY REFERENCES declaration_qa.index_jobs(job_uid),
    document_uid VARCHAR(120) NOT NULL,
    -- 只有外部快照有源版本和快照指纹。管理操作由唯一的 job_uid 标识。
    revision BIGINT CHECK (revision > 0),
    event_hash CHAR(64),
    CHECK ((revision IS NULL) = (event_hash IS NULL)),
    ready_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
    lease_until TIMESTAMPTZ,
    dispatch_attempts INTEGER NOT NULL DEFAULT 0,
    dispatch_error TEXT NOT NULL DEFAULT '',
    UNIQUE (document_uid, revision)
);
CREATE INDEX IF NOT EXISTS ix_knowledge_sync_due ON declaration_qa.knowledge_sync_events (ready_at)
    WHERE ready_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_knowledge_sync_active_doc ON declaration_qa.knowledge_sync_events (document_uid)
    WHERE ready_at IS NOT NULL;
CREATE TABLE IF NOT EXISTS declaration_qa.knowledge_sync_cursors (
    feed VARCHAR(100) PRIMARY KEY,
    cursor_value TEXT NOT NULL DEFAULT '',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 问答进程按修订隔离缓存。删除和下线也会递增，查询时不需要扫描 documents。
CREATE TABLE IF NOT EXISTS declaration_qa.knowledge_sync_state (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    revision BIGINT NOT NULL DEFAULT 0
);
INSERT INTO declaration_qa.knowledge_sync_state (singleton) VALUES (TRUE) ON CONFLICT DO NOTHING;
CREATE OR REPLACE FUNCTION declaration_qa.advance_knowledge_revision()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    UPDATE declaration_qa.knowledge_sync_state SET revision = revision + 1 WHERE singleton;
    RETURN NULL;
END;
$$;
-- 到事务提交时才更新计数，避免写入大量分块期间阻塞其他文档。
DROP TRIGGER IF EXISTS trg_advance_knowledge_revision ON declaration_qa.documents;
CREATE CONSTRAINT TRIGGER trg_advance_knowledge_revision
    AFTER INSERT OR UPDATE OR DELETE ON declaration_qa.documents
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW
    EXECUTE FUNCTION declaration_qa.advance_knowledge_revision();
COMMIT;
