import io
import time
from threading import Lock

import torch
from PIL import Image

from hybrid.local import LocalCaptioner


class LocalDemo:
    def __init__(self):
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.model = LocalCaptioner(device)
        self.adapters = {'baseline': None}
        for mode in ('gate', 'gate_xattn', 'cls_add'):
            adapter = self.model.adapter(mode)
            adapter.load_state_dict(torch.load(f'output/local/{mode}.pt',
                                               map_location=device, weights_only=True))
            self.adapters['hybrid' if mode == 'gate_xattn' else mode] = adapter.eval()
        self.lock = Lock()

    @torch.no_grad()
    def caption(self, raw):
        with self.lock:
            image = Image.open(io.BytesIO(raw)).convert('RGB')
            features = self.model.encode([image])
            captions = {}
            for key, adapter in self.adapters.items():
                start = time.perf_counter()
                x = features[0] if adapter is None else adapter(*features)
                caption = self.model.decode(x)[0]
                captions[key] = dict(caption=caption, latency_ms=round((time.perf_counter()-start)*1000))
            return dict(captions=captions, mode='blip_dino')
