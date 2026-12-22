"""Temporary synthetic TSV/HDF5 fixture for a complete Oscar train/save/test pass."""
import base64
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from oscar.modeling.modeling_bert import BertConfig, BertForImageCaptioning


def check(root):
    cfg = BertConfig(12, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64)
    cfg.img_feature_dim = 2054
    cfg.img_feature_type = 'frcnn'
    BertForImageCaptioning(cfg).save_pretrained(str(root))
    (root/'vocab.txt').write_text('[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\ndog\non\ngrass\ncat\nball\nin\n')
    (root/'fixture.yaml').write_text('feature: feat.tsv\nlabel: label.tsv\ncaption: caps.json\n')
    (root/'caps.json').write_text(json.dumps([dict(image_id='1', caption='a dog on grass')]*2))
    rng = np.random.default_rng(42)
    encoded = base64.b64encode(rng.normal(size=(2, 2054)).astype('float32')).decode()
    for name, row in [('feat', dict(num_boxes=2, features=encoded)), ('label', [{'class':'dog'}])]:
        (root/f'{name}.tsv').write_text('1\t'+json.dumps(row)+'\n')
        (root/f'{name}.lineidx').write_text('0\n')
    with h5py.File(root/'dino.h5', 'w') as f:
        f['keys'] = [b'1']
        f['cls'] = rng.normal(size=(1, 768))
        f['patches'] = rng.normal(size=(1, 64, 768))
    args = [sys.executable, '-m', 'scripts.run_oscar', '--no_cuda', '--num_workers', '0',
            '--data_dir', root, '--output_dir', root/'out', '--fusion_mode', 'gate_xattn',
            '--fusion_hidden', '32', '--dino_h5', root/'dino.h5', '--max_gen_length', '6']
    subprocess.run(args + ['--do_train', '--model_name_or_path', root, '--train_yaml', 'fixture.yaml',
                           '--num_train_epochs', '1', '--per_gpu_train_batch_size', '1',
                           '--max_img_seq_length', '3', '--max_seq_length', '12',
                           '--max_seq_a_length', '8', '--add_od_labels'], check=True)
    ckpt = next((root/'out').glob('checkpoint-*'))
    assert (ckpt/'hybrid_fusion.pt').is_file()
    subprocess.run(args + ['--do_test', '--test_yaml', 'fixture.yaml', '--eval_model_dir', ckpt,
                           '--num_beams', '2'], check=True)
    assert next(ckpt.glob('pred*.tsv')).read_text().startswith('1\t')
    print('Oscar train, save, reload and test passed.')


if __name__ == '__main__':
    with TemporaryDirectory() as d:
        check(Path(d))
