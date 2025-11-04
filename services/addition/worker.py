"""
Optional NATS worker for consuming addition command messages.

This module is optional for local testing. If you run a NATS server and
want to process messages from a subject like "addition.requests" you can
run this worker.

It is intentionally small and dependency-free for the rest of the project;
tests in this repository exercise the domain and HTTP layer without requiring NATS.
"""
import asyncio
import json
import os
import time
from typing import Any

try:
    from nats.aio.client import Client as NATS
except Exception:  # pragma: no cover - optional runtime dep
    NATS = None

from redis import asyncio as aioredis
from prometheus_client import Counter, Histogram, start_http_server

from .domain import add_operands

# Metrics
PROCESSED = Counter('addition_processed_total', 'Total processed addition messages')
ERRORS = Counter('addition_errors_total', 'Total errors processing addition messages')
DUPLICATES = Counter('addition_duplicates_total', 'Total duplicate messages ignored')
PROCESS_LATENCY = Histogram('addition_processing_seconds', 'Processing latency seconds')


async def ensure_redis(redis_url: str):
    return aioredis.from_url(redis_url, decode_responses=True)


async def handle_msg(msg, redis_client, max_retries=3, dlq_list='addition:dlq'):
    reply = msg.reply
    data = json.loads(msg.data.decode())
    req_id = data.get('id')
    idempotency_key = data.get('idempotency_key') or req_id
    payload = data.get('payload', {})
    operands = payload.get('operands', [])

    # Idempotency check
    prev = await redis_client.get(f'processed:{idempotency_key}')
    if prev is not None:
        DUPLICATES.inc()
        # respond with stored result
        resp = json.loads(prev)
        if reply:
            await msg._nc.publish(reply, json.dumps(resp).encode())
        return

    # Process
    start = time.time()
    try:
        result = add_operands(operands)
        resp = {'id': req_id, 'status': 'ok', 'result': result}
        PROCESSED.inc()
    except Exception as e:
        ERRORS.inc()
        # retry semantics: check header or payload for attempts
        attempts = data.get('attempts', 0) + 1
        if attempts > max_retries:
            # push to DLQ (redis list)
            await redis_client.rpush(dlq_list, json.dumps(data))
            resp = {'id': req_id, 'status': 'error', 'error': str(e), 'dlq': True}
        else:
            # republish with incremented attempt count and short delay
            await asyncio.sleep(min(2 ** attempts, 10))
            data['attempts'] = attempts
            await msg._nc.publish(msg.subject, json.dumps(data).encode())
            return
    finally:
        PROCESS_LATENCY.observe(time.time() - start)

    # store result for idempotency (with TTL)
    try:
        await redis_client.set(f'processed:{idempotency_key}', json.dumps(resp), ex=60 * 60 * 24)
    except Exception:
        # non-fatal
        pass

    if reply:
        await msg._nc.publish(reply, json.dumps(resp).encode())


async def run_worker(loop=None, subject: str = 'addition.requests'):
    """Run a NATS worker subscribing to `subject` and using Redis for idempotency/DLQ.

    Environment variables:
      NATS_URL - optional (e.g. nats://nats:4222)
      REDIS_URL - required (e.g. redis://redis:6379/0)
    """
    if NATS is None:
        raise RuntimeError('nats-py not available — worker cannot run')

    nats_url = os.environ.get('NATS_URL')
    redis_url = os.environ.get('REDIS_URL', 'redis://localhost:6379/0')

    # start prometheus metrics server on port 9000
    try:
        start_http_server(9000)
    except Exception:
        pass

    nc = NATS()
    connect_kwargs = {}
    if nats_url:
        connect_kwargs['servers'] = [nats_url]

    await nc.connect(**connect_kwargs)

    redis_client = await ensure_redis(redis_url)

    async def _cb(msg):
        await handle_msg(msg, redis_client)

    sid = await nc.subscribe(subject, cb=_cb)
    print(f'Subscribed to {subject} (sid={sid})')
    try:
        while True:
            await asyncio.sleep(1)
    finally:
        await nc.drain()
        await nc.close()
        await redis_client.close()


def main():
    loop = asyncio.get_event_loop()
    try:
        loop.run_until_complete(run_worker(loop))
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
