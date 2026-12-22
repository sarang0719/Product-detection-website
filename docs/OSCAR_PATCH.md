# Oscar integration

The shell scripts call `python -m scripts.run_oscar`. Keep the upstream
`oscar/run_captioning.py` unmodified. The launcher inserts the fusion arguments,
wraps the loaded model, and supplies DINOv2 features before supervised training,
SCST and decoding. It checks the expected insertion points and stops on a mismatch.
It also selects CPU when CUDA is unavailable, reads YAML with safe_load, and
supports loading saved training arguments with modern PyTorch.

The tested Oscar revision is `266075fef2486846bb7110fbb6232074e09e076d`.
From the project root in an activated Python environment, run the following.
Skip the clone and checkout when this revision is already present.

```bash
git clone https://github.com/microsoft/Oscar.git
git -C Oscar checkout 266075fef2486846bb7110fbb6232074e09e076d
pip install -r requirements-train.txt
bash scripts/setup_oscar_deps.sh
PYTHONPATH=data/oscar_deps:Oscar python -m scripts.check_oscar
PYTHONPATH=data/oscar_deps:Oscar python -m scripts.check_oscar_cli
```

The setup script installs the pinned legacy Transformers and COCO source trees
under data/oscar_deps. Keep that directory off the global PYTHONPATH so the
BLIP demo can import modern Transformers. The launcher handles this automatically.

The first check uses a small randomly initialized Oscar model and tests
zero-initialization, gradient flow and beam search. The second creates temporary
TSV and HDF5 features, trains two steps and decodes a prediction after loading
the saved checkpoint. Both checks exercise wiring only. Neither measures caption quality.

## Running VinVL with real data

Follow the COCO steps in the README. Training uses train and validation HDF5
files. Test uses the separate test HDF5 file. The hybrid checkpoint must include
hybrid_fusion.pt and the requested mode must match. Full scoring requires Java,
METEOR and Stanford CoreNLP resources for SPICE. Pass a unique third argument
to scripts/test.sh for each seed to keep separate results.

For the optional Oscar demo set BASELINE_CKPT, HYBRID_CKPT, TEST_YAML, DINO_H5,
KARPATHY_JSON and COCO_ROOT. To caption uploads, install Microsoft's
scene_graph_benchmark and its native dependencies. Set VINVL_CONFIG to
sgg_configs/vgattr/vinvl_x152c4.yaml, VINVL_WEIGHTS to vinvl_vg_x152c4.pth and
VINVL_LABELS to VG-SGG-dicts-vgoi6-clipped.json. The detector bridge takes
the top 50 scored regions and appends six normalized coordinates per region.
The native detector and full COCO training require separate verification with those assets.
