"""Generate a detailed caption locally with the Florence-2 checkpoint."""
import io
from functools import lru_cache
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageOps

MODEL_PATH = Path(__file__).resolve().parents[1] / 'data/florence-detail'
TASK = '<MORE_DETAILED_CAPTION>'
INFERENCE_LOCK = Lock()


@lru_cache(maxsize=1)
def load_model():
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    model = Florence2ForConditionalGeneration.from_pretrained(MODEL_PATH, local_files_only=True)
    return model.eval(), processor


@torch.inference_mode()
def describe_photo(raw):
    with Image.open(io.BytesIO(raw)) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    # Use CPU for the demo model while COCO training uses the Apple GPU.
    with INFERENCE_LOCK:
        model, processor = load_model()
        inputs = processor(text=TASK, images=image, return_tensors='pt')
        tokens = model.generate(**inputs, max_new_tokens=120, num_beams=3, do_sample=False)
    text = processor.batch_decode(tokens, skip_special_tokens=False)[0]
    description = processor.post_process_generation(
        text, task=TASK, image_size=image.size,
    )[TASK].strip()
    if not description:
        raise ValueError('No detailed caption generated')
    return {'description': description, 'model': 'Florence-2'}
