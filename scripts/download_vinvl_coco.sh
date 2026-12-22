#!/usr/bin/env bash
set -euo pipefail

mkdir -p data/{vinvl,vinvl_detector,dinob,vinvl_coco}
download() {
  local url=$1 path=$2
  if [ ! -s "$path" ]; then
    curl -fL --retry 3 "$url" -o "$path.part"
    mv "$path.part" "$path"
  fi
}
caption=https://huggingface.co/michelecafagna26/vinvl-base-image-captioning/resolve/main
detector=https://huggingface.co/michelecafagna26/vinvl_vg_x152c4/resolve/main
dino=https://huggingface.co/facebook/dinov2-base/resolve/main
coco=https://storage.googleapis.com/sfr-vision-language-research/datasets

for name in pytorch_model.bin config.json vocab.txt; do
  download "$caption/$name" "data/vinvl/$name"
done
for name in vinvl_vg_x152c4.pth VG-SGG-dicts-vgoi6-clipped.json; do
  download "$detector/$name" "data/vinvl_detector/$name"
done
for name in model.safetensors config.json; do
  download "$dino/$name" "data/dinob/$name"
done
for split in train test; do
  download "$coco/coco_karpathy_$split.json" "data/vinvl_coco/$split.json"
done
if [ ! -d data/vinvl_detector/scene_graph_benchmark-main ]; then
  download https://codeload.github.com/microsoft/scene_graph_benchmark/tar.gz/refs/heads/main data/vinvl_detector/source.tgz
  tar -xzf data/vinvl_detector/source.tgz -C data/vinvl_detector
fi
python -m scripts.prepare_vinvl_runtime
python -m scripts.coco_images "$@"
