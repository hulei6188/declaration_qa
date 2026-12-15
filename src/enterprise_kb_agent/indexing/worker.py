"""运行知识索引 Worker，补拉变更并经 RocketMQ 投递和消费。"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from sqlalchemy import create_engine

from enterprise_kb_agent.core.config import get_settings
from enterprise_kb_agent.indexing.sync.confluence import ConfluenceSource
from enterprise_kb_agent.indexing.sync.confluence_events import ConfluenceError
from enterprise_kb_agent.indexing.sync.dingtalk import DingTalkSource
from enterprise_kb_agent.indexing.sync.dingtalk_client import DingTalkError
from enterprise_kb_agent.indexing.sync.polling import poll_changes
from enterprise_kb_agent.indexing.sync.transport import consume_one, dispatch_one, rocketmq_client
from enterprise_kb_agent.storage.repository.sync import SyncRepository


logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-once", action="store_true", help="仅补拉一轮并持久化待投递事件")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    if not settings.effective_database_url:
        raise SystemExit("文档同步需要配置 PostgreSQL")
    sources = {}
    if settings.sync_feed_url:
        sources["变更接口"] = lambda repo: poll_changes(settings, repo)
    if settings.dingtalk_enabled:
        try:
            sources["钉钉"] = DingTalkSource(settings).poll
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    confluence = None
    if settings.confluence_base_url or settings.confluence_webhook_enabled:
        try:
            confluence = ConfluenceSource(settings)
            sources["Confluence"] = confluence.poll
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    if args.poll_once and not sources:
        raise SystemExit("请配置通用变更接口、Confluence 或启用钉钉知识源")
    if not args.poll_once and not settings.rocketmq_endpoints:
        raise SystemExit("请配置 GOV_SERVICE_AGENT_ROCKETMQ_ENDPOINTS")
    if not args.poll_once:
        try:
            import rocketmq  # noqa: F401
        except ImportError as exc:
            raise SystemExit("请安装项目依赖 rocketmq-python-client 后启动索引 Worker") from exc
    engine = create_engine(settings.effective_database_url, pool_pre_ping=True)
    repository = SyncRepository(engine)
    stop = Event()

    def poll_once(name, fetch) -> bool:
        try:
            fetch(repository)
            return True
        except ConfluenceError as exc:
            logger.error("Confluence 同步失败，%s", exc)
        except DingTalkError as exc:
            logger.error("钉钉同步失败，%s", exc)
        except Exception as exc:
            # 校验异常可能含源文档正文，日志只保留类型。
            logger.error("%s 补拉失败，保留已提交的游标 (%s)", name, type(exc).__name__)
        return False

    def poll(name, fetch):
        while not stop.is_set():
            poll_once(name, fetch)
            stop.wait(settings.sync_poll_seconds)

    def process_webhooks(source: ConfluenceSource):
        while not stop.is_set():
            try:
                if not source.process_webhooks(repository, stop):
                    stop.wait(1)
            except Exception as exc:
                # 失败通知保留至租约到期，避免把响应正文和凭据写入日志。
                error = str(exc) if isinstance(exc, ConfluenceError) else type(exc).__name__
                logger.error("Confluence Webhook 回查失败，稍后重试 (%s)", error)
                stop.wait(5)

    def relay():
        while not stop.is_set():
            try:
                with rocketmq_client(settings, producer=True) as producer:
                    while not stop.is_set():
                        if not dispatch_one(repository, producer, settings.rocketmq_topic):
                            stop.wait(1)
            except Exception as exc:
                logger.error("同步消息投递异常，稍后重连 (%s)", type(exc).__name__)
                stop.wait(5)

    try:
        if args.poll_once:
            failed = [name for name, fetch in sources.items() if not poll_once(name, fetch)]
            if failed:
                raise SystemExit("补拉失败的知识源为 " + ", ".join(failed))
            return
        from enterprise_kb_agent.application.factory import create_workflow

        # 增量任务按文档回表，只有显式的全量重建任务需要读取整个知识库。
        workflow = create_workflow(settings, preload_knowledge=False)
        try:
            workers = 1 + len(sources) + int(settings.confluence_webhook_enabled)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="knowledge-sync") as pool:
                pool.submit(relay)
                if settings.confluence_webhook_enabled and confluence is not None:
                    pool.submit(process_webhooks, confluence)
                for name, fetch in sources.items():
                    pool.submit(poll, name, fetch)
                try:
                    while not stop.is_set():
                        try:
                            with rocketmq_client(settings, producer=False) as consumer:
                                while not stop.is_set():
                                    consume_one(consumer, repository, workflow, settings)
                        except Exception as exc:
                            logger.error("同步消费异常，稍后重连 (%s)", type(exc).__name__)
                            stop.wait(5)
                except KeyboardInterrupt:
                    pass
                finally:
                    stop.set()
        finally:
            workflow.close()
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
