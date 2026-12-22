"""Small local experiment. BLIP visual tokens replace Oscar's detector regions."""
import torch
from torch.nn import functional as F
from torchvision import transforms as T
from transformers import BlipForConditionalGeneration, BlipProcessor, Dinov2Model

from .fusion import HybridFusion


class LocalCaptioner:
    def __init__(self, device):
        self.device = device
        self.proc = BlipProcessor.from_pretrained('data/blip', use_fast=False)
        self.blip = BlipForConditionalGeneration.from_pretrained('data/blip').requires_grad_(False).eval().to(device)
        self.dino = Dinov2Model.from_pretrained('data/dino').requires_grad_(False).eval().to(device)
        self.tf = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),
                             T.CenterCrop(224), T.ToTensor(),
                             T.Normalize((.485, .456, .406), (.229, .224, .225))])
        self.config = self.blip.config.text_config

    def adapter(self, mode):
        return HybridFusion(region_dim=768, pos_dim=0, dino_dim=384, hidden=128,
                            heads=4, mode=mode).to(self.device)

    @torch.no_grad()
    def encode(self, images):
        x = self.proc(images=images, return_tensors='pt').pixel_values.to(self.device)
        regions = self.blip.vision_model(x).last_hidden_state
        d = self.dino(torch.stack([self.tf(im) for im in images]).to(self.device)).last_hidden_state
        patches = d[:, 1:].transpose(1, 2).reshape(len(images), 384, 16, 16)
        return regions, d[:, 0], F.avg_pool2d(patches, 2).flatten(2).transpose(1, 2)

    def supervise(self, features, captions):
        tokens = self.proc.tokenizer(captions, padding=True, truncation=True, max_length=40,
                                     return_tensors='pt').to(self.device)
        ids = tokens.input_ids
        ids[:, 0] = self.config.bos_token_id
        labels = ids.masked_fill(tokens.attention_mask == 0, -100)
        out = self.blip.text_decoder(input_ids=ids, attention_mask=tokens.attention_mask,
                                     labels=labels, encoder_hidden_states=features)
        targets = labels[:, 1:]
        correct = (out.logits[:, :-1].detach().argmax(-1) == targets).sum().item()
        return out.loss, correct, (targets != -100).sum().item()

    @torch.no_grad()
    def decode(self, features):
        ids = torch.full((len(features), 1), self.config.bos_token_id, device=self.device)
        out = self.blip.text_decoder.generate(input_ids=ids, eos_token_id=self.config.sep_token_id,
                pad_token_id=self.config.pad_token_id, encoder_hidden_states=features,
                encoder_attention_mask=torch.ones(features.shape[:2], dtype=torch.long, device=self.device),
                max_new_tokens=25, num_beams=1, do_sample=False)
        return self.proc.batch_decode(out.cpu(), skip_special_tokens=True)
