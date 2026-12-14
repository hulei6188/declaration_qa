"""Webhook、CDC 适配器和补拉接口共用同一个文档快照协议。"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from enterprise_kb_agent.indexing.changes import fingerprint, source_metadata
from enterprise_kb_agent.rag.access import ACL_DENY_ALL_TOKEN, normalize_acl_token


def source_acl_tokens(tokens: Any) -> list[str]:
    """外部来源必须显式声明可见范围，不能回退到全员可见。"""
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("需显式指定 metadata.acl_tokens，全员可见请使用 ['all']")
    if ACL_DENY_ALL_TOKEN in tokens:
        if tokens != [ACL_DENY_ALL_TOKEN]:
            raise ValueError("拒绝访问标记不能与授权 ACL 混用")
        return [ACL_DENY_ALL_TOKEN]
    normalized = set()
    for item in tokens:
        token = normalize_acl_token(item) if isinstance(item, str) else ""
        kind, _, name = token.partition(":")
        if token != "all" and (kind not in {"user", "group", "dept"} or not name):
            raise ValueError("无效的 ACL token")
        normalized.add(token)
    return sorted(normalized)


class DocumentChange(BaseModel):
    """revision 是同一源文档严格递增的序号，删除同样需要新序号。"""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(pattern=r"^[a-zA-Z0-9._-]{1,80}$")
    external_id: str = Field(min_length=1, max_length=500)
    revision: int = Field(strict=True, gt=0, le=2**63 - 1)
    operation: Literal["upsert", "delete"]
    title: str = Field(default="", max_length=200)
    content: str = Field(default="", max_length=4_000_000)
    source_url: str = Field(default="", max_length=500)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def from_postgres_change(cls, value: Any) -> Any:
        """兼容 PostgreSQL CDC 的行事件，可选 schema/payload 外层。"""
        if not isinstance(value, dict):
            return value
        event = value.get("payload", value)
        if not isinstance(event, dict) or "op" not in event:
            return value
        op = event["op"]
        if op not in ("c", "r", "u", "d"):
            raise ValueError("不支持该 CDC 操作")
        source = event.get("source")
        if not isinstance(source, dict) or not all(isinstance(source.get(k), str) and source[k] for k in ("db", "schema", "table")):
            raise ValueError("CDC 需提供 db、schema、table")
        row = event.get("before" if op == "d" else "after")
        if not isinstance(row, dict) or type(row.get("id")) not in (str, int):
            raise ValueError("CDC 需要 id 主键")
        snapshot = {
            "source": ".".join(source[k] for k in ("db", "schema", "table")),
            "external_id": str(row["id"]), "revision": source.get("lsn"),
            "operation": "delete" if op == "d" else "upsert",
        }
        if op != "d":
            metadata = row.get("metadata")
            snapshot.update(
                title=row.get("title"), content=row.get("content"), source_url=row.get("source_url") or "",
                metadata=json.loads(metadata) if isinstance(metadata, str) else metadata,
            )
        return snapshot

    @field_validator("external_id")
    @classmethod
    def validate_external_id(cls, value: str) -> str:
        if value != value.strip() or not value:
            raise ValueError("external_id 不能为空或带首尾空白")
        return value

    @model_validator(mode="after")
    def validate_snapshot(self) -> "DocumentChange":
        if self.operation == "delete":
            if self.title or self.content or self.metadata or self.source_url:
                raise ValueError("删除只需要源、文档标识和版本号")
            return self
        if not self.title.strip() or not self.content.strip():
            raise ValueError("更新需要完整的 title 和 content")
        tokens = source_acl_tokens(self.metadata.get("acl_tokens"))
        self.metadata = {**source_metadata(self.metadata), "acl_tokens": tokens}
        return self

    @property
    def document_id(self) -> str:
        # 路径或主键只在各自的源内唯一。相同正文可具有不同的访问权限。
        return "src-" + fingerprint([self.source, self.external_id])[:40]

    @property
    def job_id(self) -> str:
        return "sync-" + fingerprint([self.document_id, self.revision])[:40]

    def job_payload(self) -> dict:
        payload = {
            "document_id": self.document_id,
            "sync": {"source": self.source, "external_id": self.external_id, "revision": self.revision},
        }
        if self.operation == "upsert":
            # 消息的版本号不参与正文和业务元数据指纹。相同快照无需重复向量化。
            payload.update(
                input_type="text", title=self.title, content=self.content, source_url=self.source_url,
                content_type="text/plain", status="published", chunking_strategy="chonkie",
                metadata={**self.metadata, "sync_source": self.source, "sync_external_id": self.external_id},
            )
        return payload


class ChangePage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[DocumentChange] = Field(max_length=100)
    next_cursor: str = Field(max_length=1024)
    has_more: bool = False
