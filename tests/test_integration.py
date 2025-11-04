import os
import time
import pytest
import httpx
from nats.aio.client import Client as NATS
import asyncio

RUN_INTEGRATION = os.environ.get('RUN_INTEGRATION', '') == 'true'


pytestmark = pytest.mark.skipif(not RUN_INTEGRATION, reason="integration tests disabled")


def wait_for_http(url, timeout=10.0):
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = httpx.get(url)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def test_addition_http_and_nats():
    # ensure services are up
    assert wait_for_http('http://localhost:8000/health')
    assert wait_for_http('http://localhost:8001/health')

    # test HTTP add endpoint
    r = httpx.post('http://localhost:8000/add', json={'operands': [7, 8]})
    assert r.status_code == 200
    assert r.json() == {'result': 15}

    # test NATS request/reply using nats-py
    async def nats_req():
        nc = NATS()
        await nc.connect(servers=["nats://127.0.0.1:4222"]) 
        # publish a request message and wait for reply
        payload = {"id": "itest-1", "payload": {"operands": [2, 3]}}
        reply = await nc.request("addition.requests", payload=json_bytes(payload), timeout=5)
        await nc.close()
        return reply

    def json_bytes(obj):
        import json
        return json.dumps(obj).encode()

    loop = asyncio.new_event_loop()
    try:
        rep = loop.run_until_complete(nats_req())
        data = rep.data.decode()
        assert 'result' in data
        assert '5' in data  # crude check
    finally:
        loop.close()
