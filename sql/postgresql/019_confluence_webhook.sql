-- 每个站点、页面只保留一条待回查通知。新通知使用新序号，避免旧请求确认掉新通知。
BEGIN;
CREATE TABLE IF NOT EXISTS declaration_qa.confluence_webhook_inbox (
    notice_id BIGSERIAL PRIMARY KEY,
    site_prefix VARCHAR(100) NOT NULL,
    page_id VARCHAR(30) NOT NULL CHECK (page_id ~ '^[1-9][0-9]{0,29}$'),
    ready_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (site_prefix, page_id)
);
CREATE INDEX IF NOT EXISTS ix_confluence_webhook_due
    ON declaration_qa.confluence_webhook_inbox (site_prefix, ready_at, notice_id);
COMMIT;
