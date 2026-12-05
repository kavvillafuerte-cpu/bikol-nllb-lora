"""REST API for the Bikol (Virac / Pandan) <-> English LoRA translator.

Run (from the repo folder that has common.py, main.py and adapter/):
    pip install fastapi uvicorn
    uvicorn api:app --host 0.0.0.0 --port 8000

Request:  POST /translate
    {"source_text": "...", "source_lang": "bcl_North", "target_lang": "eng_Latn"}
Response: {"status": "success", "translated_text": "...", "confidence_score": 0.0-1.0,
           "inference_latency_ms": 123.4}
Language codes: eng_Latn, bcl_South (Virac), bcl_North (Pandan).

Also: GET / serves the web page (index.html); POST /feedback stores a "Report Inaccurate
Translation" row in feedback.db (SQLite); GET /feedback lists the stored reports.
"""
import math
import time

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import common as C
import feedback as FB
import main as M

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TOK, MODEL = M.load_model(C.ADAPTER_DIR, DEV)
app = FastAPI(title="Bikol MT API")


class TranslateRequest(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str


class FeedbackRequest(BaseModel):
    source_text: str
    source_lang: str
    target_lang: str
    output_text: str
    comment: str = ""


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/feedback")
def add_feedback(r: FeedbackRequest):
    if r.source_lang not in C.COL or r.target_lang not in C.COL:
        raise HTTPException(400, f"Language must be one of {list(C.COL)}")
    return {"status": "saved", "id": FB.add_report(r.source_text, r.source_lang, r.target_lang,
                                                   r.output_text, r.comment[:500])}


@app.get("/feedback")
def list_feedback(limit: int = 50):
    n, rows = FB.list_reports(limit)
    return {"count": n, "reports": rows}


@app.post("/translate")
def translate(r: TranslateRequest):
    if r.source_lang not in C.COL or r.target_lang not in C.COL:
        raise HTTPException(400, f"Language must be one of {list(C.COL)}")
    if r.source_lang == r.target_lang:
        raise HTTPException(400, "source_lang and target_lang must differ")
    if not r.source_text.strip():
        raise HTTPException(400, "source_text is empty")

    TOK.src_lang = C.NLLB[r.source_lang]
    enc = TOK(C.prep_src(r.source_text, r.target_lang), return_tensors="pt",
              truncation=True, max_length=C.MAX_LEN).to(DEV)
    if DEV == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        g = MODEL.generate(**enc, forced_bos_token_id=TOK.convert_tokens_to_ids(C.NLLB[r.target_lang]),
                           num_beams=4, max_new_tokens=64, return_dict_in_generate=True, output_scores=True)
    if DEV == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000

    # sequences_scores = mean token log-probability of the best beam, so exp() gives a 0-1 confidence
    conf = math.exp(float(g.sequences_scores[0]))
    return {"status": "success",
            "translated_text": TOK.batch_decode(g.sequences, skip_special_tokens=True)[0],
            "confidence_score": round(conf, 4),
            "inference_latency_ms": round(ms, 1)}
