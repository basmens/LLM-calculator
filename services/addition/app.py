from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from prometheus_client import Counter, Histogram
import time

from .domain import add_operands


class AddRequest(BaseModel):
    operands: List[float] = Field(..., description="List of numbers to add")
    idempotency_key: Optional[str] = Field(None, description="Optional idempotency key")


class AddResponse(BaseModel):
    result: float


app = FastAPI(title="Addition Service", version="0.1")

# Metrics for HTTP endpoint
HTTP_PROCESSED = Counter('addition_http_processed_total', 'HTTP addition processed')
HTTP_ERRORS = Counter('addition_http_errors_total', 'HTTP addition errors')
HTTP_LATENCY = Histogram('addition_http_processing_seconds', 'HTTP processing latency')


@app.get('/metrics')
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}


@app.post("/add", response_model=AddResponse)
def add(req: AddRequest):
    start = time.time()
    try:
        result = add_operands(req.operands)
        HTTP_PROCESSED.inc()
        return AddResponse(result=result)
    except ValueError as e:
        HTTP_ERRORS.inc()
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        HTTP_LATENCY.observe(time.time() - start)


@app.get("/health")
def health():
    return {"status": "ok"}
