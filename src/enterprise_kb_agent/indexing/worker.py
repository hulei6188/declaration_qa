"""运行知识索引 Worker，补拉变更并经 RocketMQ 投递和消费。"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from sqlalchemy import create_engine

from enterprise_kb_agent.core.config import get_settings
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
    if args.poll_once and not settings.sync_feed_url:
        raise SystemExit("请配置 GOV_SERVICE_AGENT_SYNC_FEED_URL")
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

    def poll():
        while not stop.is_set():
            try:
                poll_changes(settings, repository)
            except Exception as exc:
                # 校验异常可能含源文档正文，日志只保留类型。
                logger.error("变更补拉失败，保留已提交的游标 (%s)", type(exc).__name__)
            stop.wait(settings.sync_poll_seconds)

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
            poll_changes(settings, repository)
            return
        from enterprise_kb_agent.application.factory import create_workflow

        workflow = create_workflow(settings)
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="knowledge-sync") as pool:
                pool.submit(relay)
                if settings.sync_feed_url:
                    pool.submit(poll)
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
