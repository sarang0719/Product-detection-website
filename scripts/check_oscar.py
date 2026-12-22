"""Exercise Oscar training and generation with random tensors. No quality metric."""
import torch
from oscar.modeling.modeling_bert import BertConfig, BertForImageCaptioning

from hybrid.fusion import HybridCaptioner, HybridFusion


def main():
    torch.manual_seed(42)
    cfg = BertConfig(64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                     intermediate_size=64, hidden_dropout_prob=0, attention_probs_dropout_prob=0)
    cfg.img_feature_dim = 2054
    cfg.img_feature_type = 'frcnn'
    oscar = BertForImageCaptioning(cfg)
    fusion = HybridFusion(hidden=32, heads=4, dropout=0)
    model = HybridCaptioner(oscar, fusion)
    inputs = dict(input_ids=torch.tensor([[1, 3, 2, 0, 0]] * 2),
                  attention_mask=torch.ones(2, 8, 8, dtype=torch.long),
                  token_type_ids=torch.zeros(2, 5, dtype=torch.long),
                  masked_pos=torch.tensor([[0, 1, 0, 0, 0]] * 2),
                  img_feats=torch.randn(2, 3, 2054))
    targets = torch.tensor([[9], [11]])
    baseline = oscar(**inputs, masked_ids=targets)[0]
    inputs.update(dino_cls=torch.randn(2, 768), dino_patches=torch.randn(2, 64, 768))
    loss = model(**inputs, masked_ids=targets)[0]
    assert torch.equal(loss, baseline)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=.001)
    loss.backward()
    assert fusion.out.weight.grad.abs().sum() > 0
    optimizer.step()
    model.eval()
    with torch.no_grad():
        ids, scores = model(**inputs, is_decode=True, max_length=5, num_beams=2,
                            bos_token_id=1, eos_token_ids=[2], pad_token_id=0,
                            mask_token_id=3, do_sample=False, temperature=1., top_k=0,
                            top_p=1., repetition_penalty=1., length_penalty=1.,
                            num_return_sequences=1, od_labels_start_posid=5)
    assert ids.shape == (2, 1, 5) and torch.isfinite(scores).all()
    print('Oscar passed baseline equivalence, gradient update and beam decoding.')


if __name__ == '__main__':
    main()
