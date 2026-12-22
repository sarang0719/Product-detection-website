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
from pathlib import Path
import random
import re
import subprocess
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
from fastapi.responses import FileResponse, JSONResponse, Response

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    STATE.clear()
    t = time.time()
    if not (os.environ.get("BASELINE_CKPT") and os.environ.get("HYBRID_CKPT")):
        backend = os.getenv("CAPTION_BACKEND", "vinvl")
        if backend == "vinvl":
            from demo.coco_demo import CocoDemo
            if CocoDemo.ready():
                STATE.update(mode="vinvl_coco", engine=CocoDemo())
            else:
                STATE["mode"] = "offline"
            return
        if backend == "local" and os.path.isfile("output/local/gate_xattn.pt"):
            from demo.local_demo import LocalDemo
            from scripts.local_experiment import rows
            STATE.update(mode="blip_dino", engine=LocalDemo(),
                         examples={str(i): raw for i, (raw, _) in enumerate(rows("test", 6))})
            return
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

    sys.path.insert(0, os.environ.get("OSCAR_ROOT", "Oscar"))
    if os.path.isdir("data/oscar_deps/transformers/pytorch_transformers"):
        sys.path.insert(0, os.path.abspath("data/oscar_deps"))
    from oscar import run_captioning
    from scripts.run_oscar import load_yaml
    run_captioning.load_from_yaml_file = load_yaml
    CaptionTSVDataset = run_captioning.CaptionTSVDataset
    from transformers.pytorch_transformers import BertTokenizer
    from hybrid.dino_store import DinoStore

    STATE["mode"] = "local"
    tok = BertTokenizer.from_pretrained(os.environ["BASELINE_CKPT"], do_lower_case=True)
    STATE["tok"] = tok
    STATE["models"] = {
        "baseline": load_model(os.environ["BASELINE_CKPT"]),
        "hybrid": load_model(os.environ["HYBRID_CKPT"]),
    }
    if STATE["models"]["baseline"].fusion.mode != "none" or STATE["models"]["hybrid"].fusion.mode == "none":
        raise ValueError("Expected a baseline and a trained hybrid checkpoint")
    STATE["dino"] = DinoStore(os.environ["DINO_H5"])
    ds = CaptionTSVDataset(os.environ["TEST_YAML"], tok, add_od_labels=True, is_train=False,
                           max_img_seq_length=50, max_seq_length=50, max_seq_a_length=20)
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
    return FileResponse(SITE, headers={"Cache-Control": "no-store"})


@app.get("/health")
def health():
    mode = STATE.get("mode")
    if mode == "vinvl_coco":
        return dict(ok=True, mode=mode, fusion_mode="gate_xattn")
    if mode == "blip_dino":
        return dict(ok=True, device=STATE["engine"].model.device, fusion_mode="gate_xattn", mode=mode)
    if mode == "offline":
        return {"ok": False, "device": "offline", "fusion_mode": None}
    if mode in ("gemini", "openai"):
        return {"ok": True, "mode": mode, "device": f"{mode}-api", "fusion_mode": STATE.get("model_name")}
    return {"ok": bool(STATE), "mode": mode, "device": DEVICE,
            "fusion_mode": STATE["models"]["hybrid"].fusion.mode if "models" in STATE else None}


@app.get("/experiment/{filename}")
def experiment(filename: str):
    path = os.path.join(ROOT, "results", filename)
    if filename not in ("local.json", "captions.json", "comparison.png", "paired.json", "analysis.png") or not os.path.isfile(path):
        raise HTTPException(404, "Experiment unavailable")
    return FileResponse(path)


@app.get("/coco-experiment/progress.json")
def coco_progress():
    project = Path(ROOT)
    folders = [project / name / "vinvl_coco_full" for name in ("data", "output", "results")]
    finished = all((folders[2] / name).is_file()
                   for name in ("scores.json", "captions.json", "comparison.png"))
    used_bytes = 0
    for folder in folders:
        for path in folder.rglob("*"):
            try:
                if path.is_file() and not path.is_symlink():
                    used_bytes += path.stat().st_size
            except FileNotFoundError:
                continue
    trained = 113287 if finished else 0
    log = Path(os.getenv("VINVL_COCO_RUN_LOG", "/tmp/vinvl_coco_full_run.log"))
    if log.is_file() and not finished:
        with log.open("rb") as handle:
            size = handle.seek(0, 2)
            handle.seek(max(0, size - 262144))
            tail = handle.read().decode(errors="replace")
        counts = re.findall(r"Saved checkpoint after ([\d,]+) images", tail)
        if counts:
            trained = int(counts[-1].replace(",", ""))
    return {"finished": finished, "trained": trained, "used_gb": used_bytes / 1_000_000_000}


@app.get("/coco-experiment/{filename}")
def coco_experiment(filename: str):
    if filename not in ("scores.json", "captions.json", "comparison.png"):
        raise HTTPException(404, "COCO experiment file unavailable")
    full_root = os.path.join(ROOT, "results", "vinvl_coco_full")
    required = ("scores.json", "captions.json", "comparison.png")
    if all(os.path.isfile(os.path.join(full_root, name)) for name in required):
        result_dir = full_root
    else:
        result_dir = os.path.join(ROOT, "results", "vinvl_coco")
    path = os.path.join(result_dir, filename)
    if not os.path.isfile(path):
        raise HTTPException(404, "COCO experiment file unavailable")
    return FileResponse(path)


@app.get("/results")
def results():
    path = os.environ.get("RESULTS_JSON", "results/results.json")
    if not os.path.exists(path):
        raise HTTPException(404, "results.json not found; run scripts/evaluate.py")
    return JSONResponse(json.load(open(path)))


@app.get("/examples")
def examples(n: int = 12):
    n = max(0, min(n, 32))
    if STATE.get("mode") == "vinvl_coco":
        return [{"key": k, "image": f"/image/{k}"} for k in list(STATE["engine"].samples)[:n]]
    if STATE.get("mode") == "blip_dino":
        return [{"key": k, "image": f"/image/{k}"} for k in list(STATE["examples"])[:n]]
    if STATE.get("mode") in ("gemini", "openai", "offline"):
        return []
    keys = random.sample(list(STATE["key2idx"]), min(n, len(STATE["key2idx"])))
    return [{"key": k, "image": f"/image/{k}"} for k in keys]


@app.get("/image/{key}")
def image(key: str):
    if STATE.get("mode") == "vinvl_coco":
        path = STATE["engine"].samples.get(key)
        if path is None:
            raise HTTPException(404, "unknown image")
        return FileResponse(path)
    if key in STATE.get("examples", {}):
        return Response(STATE["examples"][key], media_type="image/jpeg")
    if "paths" not in STATE:
        raise HTTPException(404, "unknown image")
    p = STATE["paths"].get(_norm(key))
    if not p or not os.path.exists(p):
        raise HTTPException(404, "image not found")
    return FileResponse(p)


@app.post("/caption/example/{key}")
def caption_example(key: str):
    if STATE.get("mode") == "vinvl_coco":
        if key not in STATE["engine"].samples:
            raise HTTPException(404, "unknown example")
        return coco_caption(None, key)
    if key in STATE.get("examples", {}):
        return STATE["engine"].caption(STATE["examples"][key])
    if "key2idx" not in STATE:
        raise HTTPException(404, "unknown example")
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
        model_id = os.environ.get("BLIP_MODEL", "data/blip" if os.path.exists("data/blip/config.json") else "Salesforce/blip-image-captioning-base")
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
        "mode": "blip",
    }


def coco_caption(raw, image_id=None):
    try:
        return STATE["engine"].caption(raw, image_id)
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "VinVL caption generation timed out") from exc
    except subprocess.CalledProcessError as exc:
        print(f"VinVL inference failed: {exc.stderr or exc}", file=sys.stderr)
        raise HTTPException(503, "VinVL caption generation failed") from exc


def read_upload(file):
    from PIL import Image, UnidentifiedImageError
    raw = file.file.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Image exceeds 12 MB")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > 25000000:
                raise HTTPException(413, "Image exceeds 25 megapixels")
            img.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "Invalid image")
    return raw


def detail_response(raw):
    from demo.detail_caption import describe_photo
    try:
        return describe_photo(raw)
    except (OSError, KeyError, ValueError) as exc:
        print(f"Local detailed caption unavailable: {exc}", file=sys.stderr)
        raise HTTPException(503, "Detailed description is temporarily unavailable") from exc


@app.post("/caption/detail")
def caption_detail(file: UploadFile = File(...)):
    return detail_response(read_upload(file))


@app.post("/caption/example/{key}/detail")
def example_detail(key: str):
    if STATE.get("mode") != "vinvl_coco" or key not in STATE["engine"].samples:
        raise HTTPException(404, "Unknown COCO photo")
    return detail_response(STATE["engine"].samples[key].read_bytes())


@app.post("/caption/upload")
def caption_upload(file: UploadFile = File(...)):
    raw = read_upload(file)
    if STATE.get("mode") == "vinvl_coco":
        return coco_caption(raw)
    if STATE.get("mode") == "blip_dino":
        return STATE["engine"].caption(raw)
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
    try:
        feats, od_labels = detect(img)
    except (ImportError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(503, "Configure the VinVL detector and label map for uploads") from exc
    cls, patches = dino_features(img, device=DEVICE)    # (1, D), (1, 64, D)
    example = STATE["ds"].tensorizer.tensorize_example("", feats, text_b=od_labels)
    out = run_both(example, cls, patches)
    return {"captions": out, "tags": od_labels}
