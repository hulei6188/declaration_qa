"""评测专用 RocketMQ Topic；消息只包含 run_id。"""

from contextlib import contextmanager
import re


@contextmanager
def rocketmq_client(settings, *, producer):
    from rocketmq import ClientConfiguration, Credentials, FilterExpression, Producer, SimpleConsumer

    topic = settings.evaluation_rocketmq_topic
    config = ClientConfiguration(
        settings.rocketmq_endpoints,
        Credentials(settings.rocketmq_access_key, settings.rocketmq_secret_key),
        request_timeout=3,
    )
    client = Producer(config, topics=[topic], tls_enable=settings.rocketmq_tls) if producer else SimpleConsumer(
        config, settings.evaluation_rocketmq_group, {topic: FilterExpression()},
        await_duration=5, tls_enable=settings.rocketmq_tls,
    )
    client.startup()
    try:
        yield client
    finally:
        client.shutdown()


def dispatch_one(repository, producer, topic):
    from rocketmq import Message

    claimed = repository.claim_dispatch()
    if not claimed:
        return False
    run_id, token = claimed
    try:
        message = Message()
        message.topic = topic
        message.keys = run_id
        message.body = run_id.encode("ascii")
        producer.send(message)
    except Exception as exc:
        repository.send_failed(run_id, token, type(exc).__name__)
        raise
    return True


def decode_run_id(body):
    if not isinstance(body, bytes) or not re.fullmatch(rb"eval-run-[0-9a-f]{32}", body):
        raise ValueError("Invalid evaluation message")
    return body.decode("ascii")
