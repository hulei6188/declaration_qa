"""补拉源系统的变更页。游标属于源系统，不能用 Webhook 的到达时间覆盖。"""

from __future__ import annotations

import logging

import requests

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.changes import content_hash
from enterprise_kb_agent.indexing.sync.events import ChangePage
from enterprise_kb_agent.storage.repository.sync import SyncRepository


logger = logging.getLogger(__name__)


def poll_changes(settings: GovServiceAgentSettings, repository: SyncRepository) -> int:
    """仅从运维配置的变更接口读取。单次有页数上限，下次从最后提交的游标继续。"""
    url = settings.sync_feed_url
    if not url:
        return 0
    feed = content_hash(url)
    cursor = repository.cursor(feed)
    seen = {cursor}
    count = 0
    with requests.Session() as session:
        if settings.sync_feed_token:
            session.headers["Authorization"] = f"Bearer {settings.sync_feed_token}"
        for _ in range(100):
            response = session.get(
                url, params={"cursor": cursor, "limit": 100},
                timeout=settings.external_request_timeout_seconds, allow_redirects=False,
            )
            if response.status_code != 200:
                raise RuntimeError(f"变更源返回 HTTP {response.status_code}")
            page = ChangePage.model_validate_json(response.content)
            if not page.next_cursor and (cursor or page.has_more or page.events):
                raise ValueError("变更源不得清空游标")
            if page.next_cursor in seen and (page.has_more or page.events or page.next_cursor != cursor):
                raise ValueError("变更源返回重复游标")
            if not settings.acl_enabled and any(
                event.operation == "upsert" and "all" not in event.metadata["acl_tokens"] for event in page.events
            ):
                raise ValueError("同步受限文档前请先启用知识库 ACL")
            inserted = repository.accept_page(feed, cursor, page)
            if inserted is None:
                break
            count += inserted
            if not page.has_more:
                break
            cursor = page.next_cursor
            seen.add(cursor)
    logger.info("补拉结束，新增 %d 条同步任务", count)
    return count
