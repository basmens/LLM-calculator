from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from .tokenizer_impl import Tokenizer, UnknownTokenError
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST, Counter
import time

# simple metrics
TOK_ENCODES = Counter('tokenizer_encode_total', 'Total encode requests')
TOK_DECODES = Counter('tokenizer_decode_total', 'Total decode requests')


class EncodeRequest(BaseModel):
    text: str


class DecodeRequest(BaseModel):
    ids: list[int]


app = FastAPI(title="Tokenizer Service", version="0.1")
_tok = Tokenizer()


@app.post('/encode')
def encode(req: EncodeRequest):
    start = time.time()
    try:
        ids = _tok.encode(req.text)
        TOK_ENCODES.inc()
    except UnknownTokenError as e:
        raise HTTPException(status_code=400, detail={'unknown_chars': e.unknown_chars})
    return {'ids': ids}


@app.post('/decode')
def decode(req: DecodeRequest):
    start = time.time()
    try:
        text = _tok.decode(req.ids)
        TOK_DECODES.inc()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {'text': text}


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/metrics')
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}
