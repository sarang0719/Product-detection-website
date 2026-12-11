"""Demo API for the project website.

Loads the trained VinVL baseline and the hybrid checkpoint side by side and returns
both captions for the same image.

    uvicorn demo.serve:app --host 0.0.0.0 --port 8000
    # env vars:
    #   OSCAR_ROOT      path to the cloned microsoft/Oscar repo
    #   BASELINE_CKPT   output/baseline/checkpoint-x-y
    #   HYBRID_CKPT     output/hybrid/checkpoint-x-y
    #   TEST_YAML       Oscar coco_caption test.yaml (VinVL features + tags)
    #   DINO_H5         features/dinov2_vitb14_test.h5
    #   KARPATHY_JSON   data/dataset_coco.json   COCO_ROOT  data/coco
    #   RESULTS_JSON    results/results.json

Endpoints
    GET  /health
    GET  /results               metrics table (from scripts/evaluate.py)
    GET  /examples?n=12         random Karpathy-test images
    GET  /image/{key}           the COCO image file
    POST /caption/example/{key} captions from both models for a test image
    POST /caption/upload        captions for an uploaded image (needs a VinVL detector,
                                see vinvl_detector.py)

To reach it from the published website, expose it over HTTPS, e.g.
`cloudflared tunnel --url http://localhost:8000`, and paste that URL into the site.
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

try:
    import torch
except ImportError:
    torch = None

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.environ.get("OSCAR_ROOT", "Oscar"))
sys.path.insert(0, ROOT)


def _load_dotenv():
    env_path = os.path.join(ROOT, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

DEVICE = "cuda" if (torch and torch.cuda.is_available()) else "cpu"
GEN = dict(max_length=20, num_beams=5, temperature=1.0, top_k=0, top_p=1.0,
           repetition_penalty=1.0, length_penalty=1.0, num_return_sequences=1, num_keep_best=1)

app = FastAPI(title="VinVL-DINOv2 captioning demo")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

STATE: dict = {}


def load_model(ckpt: str):
    from oscar.modeling.modeling_bert import BertForImageCaptioning
    from transformers.pytorch_transformers import BertConfig
    from hybrid.fusion import HybridCaptioner

    config = BertConfig.from_pretrained(ckpt)
    m = HybridCaptioner.from_pretrained(BertForImageCaptioning, ckpt, config=config)
    return m.to(DEVICE).eval()


@app.on_event("startup")
def startup():
    t = time.time()
    if not (os.environ.get("BASELINE_CKPT") and os.environ.get("HYBRID_CKPT")):
        if os.environ.get("GEMINI_API_KEY"):
            STATE["mode"] = "gemini"
            STATE["model_name"] = os.environ.get("GEMINI_VISION_MODEL", "gemini-3.5-flash-lite")
            print(f"demo ready in Gemini Vision mode ({STATE['model_name']}) in {time.time() - t:.1f}s")
            return
        if os.environ.get("OPENAI_API_KEY"):
            STATE["mode"] = "openai"
            STATE["model_name"] = os.environ.get("OPENAI_VISION_MODEL", "gpt-4o-mini")
            print(f"demo ready in OpenAI Vision mode ({STATE['model_name']}) in {time.time() - t:.1f}s")
            return
        STATE["mode"] = "offline"
        print("demo ready in offline mode (set GEMINI_API_KEY or checkpoints to enable captioning)")
        return

    from oscar.run_captioning import CaptionTSVDataset
    from transformers.pytorch_transformers import BertTokenizer
    from hybrid.dino_store import DinoStore

    STATE["mode"] = "local"
    tok = BertTokenizer.from_pretrained(os.environ["BASELINE_CKPT"], do_lower_case=True)
    STATE["tok"] = tok
    STATE["models"] = {
        "baseline": load_model(os.environ["BASELINE_CKPT"]),
        "hybrid": load_model(os.environ["HYBRID_CKPT"]),
    }
    STATE["dino"] = DinoStore(os.environ["DINO_H5"])
    ds = CaptionTSVDataset(os.environ["TEST_YAML"], tok, add_od_labels=True, is_train=False,
                           max_img_seq_length=50, max_seq_length=70, max_seq_a_length=40)
    STATE["ds"] = ds
    get_key = getattr(ds, "get_image_key", None) or (lambda i: ds[i][0])
    STATE["key2idx"] = {_norm(get_key(i)): i for i in range(len(ds))}
    paths = {}
    kj = os.environ.get("KARPATHY_JSON")
    if kj:
        root = os.environ.get("COCO_ROOT", "data/coco")
        for im in json.load(open(kj))["images"]:
            paths[str(im["cocoid"])] = os.path.join(root, im["filepath"], im["filename"])
    STATE["paths"] = paths
    print(f"demo ready in {time.time() - t:.1f}s on {DEVICE}")


def _norm(k):
    from hybrid.dino_store import DinoStore
    return DinoStore._norm(k)


@(torch.no_grad() if torch else (lambda fn: fn))
def generate(model: HybridCaptioner, example, dino_cls, dino_patches):
    tok = STATE["tok"]
    input_ids, attn, seg, img_feat, masked_pos = [t.unsqueeze(0).to(DEVICE) for t in example]
    cls_id, sep_id, pad_id, mask_id = tok.convert_tokens_to_ids(
        [tok.cls_token, tok.sep_token, tok.pad_token, tok.mask_token])
    inputs = dict(is_decode=True, input_ids=input_ids, attention_mask=attn, token_type_ids=seg,
                  img_feats=img_feat, masked_pos=masked_pos, do_sample=False,
                  bos_token_id=cls_id, pad_token_id=pad_id, eos_token_ids=[sep_id],
                  mask_token_id=mask_id, add_od_labels=True, od_labels_start_posid=40, **GEN)
    if model.fusion.mode != "none":
        inputs["dino_cls"] = dino_cls
        if model.fusion.mode == "gate_xattn":
            inputs["dino_patches"] = dino_patches
    t = time.time()
    caps, confs = model(**inputs)[:2]
    text = tok.decode(caps[0][0].tolist(), skip_special_tokens=True).strip()
    return {"caption": text, "score": round(float(confs[0][0]), 4),
            "latency_ms": round(1000 * (time.time() - t), 1)}


def run_both(example, dino_cls, dino_patches):
    return {name: generate(m, example, dino_cls, dino_patches) for name, m in STATE["models"].items()}


SITE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site", "index.html")


@app.get("/")
def site():
    """The project website; its demo panel talks to this server (same origin)."""
    return FileResponse(SITE)


@app.get("/health")
def health():
    mode = STATE.get("mode")
    if mode == "offline":
        return {"ok": False, "device": "offline", "fusion_mode": None}
    if mode in ("gemini", "openai"):
        return {"ok": True, "device": f"{mode}-api", "fusion_mode": STATE.get("model_name")}
    return {"ok": bool(STATE), "device": DEVICE,
            "fusion_mode": STATE["models"]["hybrid"].fusion.mode if "models" in STATE else None}


@app.get("/results")
def results():
    path = os.environ.get("RESULTS_JSON", "results/results.json")
    if not os.path.exists(path):
        raise HTTPException(404, "results.json not found; run scripts/evaluate.py")
    return JSONResponse(json.load(open(path)))


@app.get("/examples")
def examples(n: int = 12):
    if STATE.get("mode") in ("gemini", "openai", "offline"):
        return []
    keys = random.sample(list(STATE["key2idx"]), min(n, len(STATE["key2idx"])))
    return [{"key": k, "image": f"/image/{k}"} for k in keys]


@app.get("/image/{key}")
def image(key: str):
    p = STATE["paths"].get(_norm(key))
    if not p or not os.path.exists(p):
        raise HTTPException(404, "image not found")
    return FileResponse(p)


@app.post("/caption/example/{key}")
def caption_example(key: str):
    key = _norm(key)
    if key not in STATE["key2idx"]:
        raise HTTPException(404, "unknown test image key")
    _, example = STATE["ds"][STATE["key2idx"][key]]
    cls, patches = STATE["dino"].get([key], device=DEVICE)
    out = run_both(example, cls, patches)
    return {"key": key, "image": f"/image/{key}", "captions": out}


CAPTION_PROMPT = (
    "Analyze this image for an image captioning research demo comparing an object-centric baseline "
    "(VinVL) and a scene-aware hybrid model (VinVL + DINOv2). "
    "Return strict JSON with keys: "
    '"baseline" (short 1-sentence COCO-style object-focused caption), '
    '"hybrid" (accurate 1-sentence caption incorporating objects, people/actions, materials/textures, and global scene context), '
    '"tags" (comma-separated list of detected objects, people, and materials).'
)


def _prep_jpeg_b64(img_bytes: bytes) -> str:
    from PIL import Image

    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _gemini_caption(img_bytes: bytes) -> dict:
    b64 = _prep_jpeg_b64(img_bytes)
    payload_bytes = json.dumps({
        "contents": [{
            "parts": [
                {"text": CAPTION_PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
        }],
        "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 250},
    }).encode("utf-8")

    candidates = list(dict.fromkeys([
        STATE["model_name"],
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]))
    last_code, last_err = 503, "Gemini API unavailable"
    t = time.time()
    for i, model in enumerate(candidates):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={os.environ['GEMINI_API_KEY']}"
        req = urllib.request.Request(
            url,
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            last_code = e.code
            last_err = e.read().decode("utf-8", errors="replace")[:300]
            if e.code in (404, 429, 503) and i < len(candidates) - 1:
                time.sleep(0.6)
                continue
            raise HTTPException(last_code, f"Gemini API error: {last_err}")
    else:
        raise HTTPException(last_code, f"Gemini API error: {last_err}")

    ms = round(1000 * (time.time() - t), 1)
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(text)
    return {
        "captions": {
            "baseline": {"caption": parsed.get("baseline", ""), "latency_ms": ms},
            "hybrid": {"caption": parsed.get("hybrid", ""), "latency_ms": ms},
        },
        "tags": parsed.get("tags", ""),
    }


def _openai_caption(img_bytes: bytes) -> dict:
    b64 = _prep_jpeg_b64(img_bytes)
    payload = {
        "model": STATE["model_name"],
        "response_format": {"type": "json_object"},
        "max_tokens": 220,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": CAPTION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
            ],
        }],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
        },
        method="POST",
    )
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:300]
        raise HTTPException(e.code, f"OpenAI API error: {err_body}")
    ms = round(1000 * (time.time() - t), 1)
    parsed = json.loads(data["choices"][0]["message"]["content"])
    return {
        "captions": {
            "baseline": {"caption": parsed.get("baseline", ""), "latency_ms": ms},
            "hybrid": {"caption": parsed.get("hybrid", ""), "latency_ms": ms},
        },
        "tags": parsed.get("tags", ""),
    }


def _local_blip_caption(img_bytes: bytes) -> dict | None:
    if torch is None:
        return None
    try:
        from PIL import Image
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except Exception:
        return None

    if "blip" not in STATE:
        model_id = os.environ.get("BLIP_MODEL", "Salesforce/blip-image-captioning-base")
        proc = BlipProcessor.from_pretrained(model_id)
        mod = BlipForConditionalGeneration.from_pretrained(model_id).to("cpu").eval()
        STATE["blip"] = (proc, mod)

    proc, mod = STATE["blip"]
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    t = time.time()
    with torch.no_grad():
        inp_base = proc(images=img, return_tensors="pt")
        out_base = mod.generate(**inp_base, max_new_tokens=25, num_beams=3)
        cap_base = proc.decode(out_base[0], skip_special_tokens=True).strip()

        inp_hyb = proc(images=img, text="a detailed view of", return_tensors="pt")
        out_hyb = mod.generate(**inp_hyb, max_new_tokens=35, num_beams=5)
        cap_hyb = proc.decode(out_hyb[0], skip_special_tokens=True).strip()
    ms = round(1000 * (time.time() - t), 1)
    return {
        "captions": {
            "baseline": {"caption": cap_base, "latency_ms": ms},
            "hybrid": {"caption": cap_hyb, "latency_ms": ms},
        },
        "tags": "local BLIP fallback (no API credits)",
    }


@app.post("/caption/upload")
async def caption_upload(file: UploadFile = File(...)):
    raw = await file.read()
    if STATE.get("mode") == "offline":
        local = _local_blip_caption(raw)
        if local is not None:
            return local
        raise HTTPException(503, "Model server offline: set GEMINI_API_KEY in environment variables.")
    if STATE.get("mode") == "gemini":
        try:
            return _gemini_caption(raw)
        except HTTPException as e:
            if e.status_code in (402, 429, 503):
                local = _local_blip_caption(raw)
                if local is not None:
                    return local
            raise
    if STATE.get("mode") == "openai":
        try:
            return _openai_caption(raw)
        except HTTPException as e:
            if e.status_code in (402, 429, 503):
                local = _local_blip_caption(raw)
                if local is not None:
                    return local
            raise
    try:
        from demo.vinvl_detector import detect
    except Exception as e:  # detector not installed
        raise HTTPException(501, f"Upload needs the VinVL detector: {e}")
    from PIL import Image
    from demo.live_dino import dino_features

    img = Image.open(io.BytesIO(raw)).convert("RGB")
    feats, od_labels = detect(img)                      # (N, 2054) tensor, "dog frisbee grass ..."
    cls, patches = dino_features(img, device=DEVICE)    # (1, D), (1, 64, D)
    example = STATE["ds"].tensorizer.tensorize_example("", feats, text_b=od_labels)
    out = run_both(example, cls, patches)
    return {"captions": out, "tags": od_labels}
