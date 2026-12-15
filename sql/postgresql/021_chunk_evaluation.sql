BEGIN;

-- 保留本次执行的 chunk 标注和实际排名；历史文档口径结果不做推测性回填。
ALTER TABLE declaration_qa.eval_run_items
    ADD COLUMN IF NOT EXISTS retrieval_evaluation JSONB NOT NULL DEFAULT '{}'::jsonb;

COMMENT ON COLUMN declaration_qa.eval_run_items.retrieval_evaluation IS
    '检索评测口径、版本、K、期望 chunk、实际 chunk 排名及各 K 命中明细';

COMMIT;
