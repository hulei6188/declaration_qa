"""RocketMQ 5 仅传递任务标识。正文、ACL 和重试状态均以 PostgreSQL 为准。"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager

from enterprise_kb_agent.core.config import GovServiceAgentSettings
from enterprise_kb_agent.indexing.service.processor import process_index_job
from enterprise_kb_agent.storage.repository.sync import SyncRepository


logger = logging.getLogger(__name__)


@contextmanager
def rocketmq_client(settings: GovServiceAgentSettings, *, producer: bool):
    from rocketmq import ClientConfiguration, Credentials, FilterExpression, Producer, SimpleConsumer

    config = ClientConfiguration(
        settings.rocketmq_endpoints,
        Credentials(settings.rocketmq_access_key, settings.rocketmq_secret_key),
    )
    if producer:
        client = Producer(config, topics=[settings.rocketmq_topic], tls_enable=settings.rocketmq_tls)
    else:
        client = SimpleConsumer(
            config, settings.rocketmq_group, {settings.rocketmq_topic: FilterExpression()},
            await_duration=5, tls_enable=settings.rocketmq_tls,
        )
    client.startup()
    try:
        yield client
    finally:
        client.shutdown()


def dispatch_one(repository: SyncRepository, producer, topic: str) -> bool:
    from rocketmq import Message

    job_id = repository.claim()
    if not job_id:
        return False
    try:
        message = Message()
        message.topic = topic
        message.keys = job_id
        message.body = job_id.encode("ascii")
        producer.send(message)
    except Exception as exc:
        # 发送超时也可能已经投递，消费者必须允许重复消息。
        repository.send_failed(job_id, type(exc).__name__)
        logger.error("同步任务 %s 投递失败，将自动补发", job_id)
        raise
    return True


def process_delivery(job_id: str, repository: SyncRepository, workflow, settings: GovServiceAgentSettings) -> None:
    store = workflow.audit_store
    with repository.delivery(job_id) as delivery:
        if delivery is None:
            return
        job = store.get_index_job(job_id)
        if not job:
            raise RuntimeError("同步任务不存在")
        if job["status"] in {"failed", "succeeded", "cancelled"}:
            delivery.schedule(None)
            return
        payload = job["payload"]
        if delivery.superseded:
            store.update_index_job(
                job_uid=job_id, status="succeeded", progress=100, message="已收到更新版本，跳过旧事件",
                payload={**payload, "skipped": True, "outcome": "superseded"},
            )
            delivery.schedule(None)
            return
        attempts = int((payload.get("retry") or {}).get("attempts", 0))
        result = process_index_job(
            job_id, workflow=workflow, job_store=store, settings=settings,
            retries_remaining=max(0, settings.index_job_max_retries - attempts),
        )
        delay = None
        if result["status"] == "pending":
            delay = settings.index_job_retry_interval_seconds * 3**attempts
            logger.warning("同步任务 %s 将在 %d 秒后重试", job_id, delay)
        elif result["status"] == "failed":
            logger.error("同步任务 %s 已耗尽重试，等待人工处理", job_id)
        delivery.schedule(delay)


def consume_one(consumer, repository: SyncRepository, workflow, settings: GovServiceAgentSettings) -> bool:
    messages = consumer.receive(1, invisible_duration=60)
    for message in messages:
        if re.fullmatch(rb"(?:sync-[0-9a-f]{40}|[0-9a-f]{32})", message.body):
            process_delivery(message.body.decode("ascii"), repository, workflow, settings)
        else:
            logger.error("忽略专用同步 Topic 中格式错误的消息 %s", message.message_id)
        # 成功、跳过或重试安排已持久化才确认。进程异常退出时由 MQ 或租期超时补投。
        consumer.ack(message)
    return bool(messages)
