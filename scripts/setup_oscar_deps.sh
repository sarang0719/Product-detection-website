#!/usr/bin/env bash
# Keep Oscar's legacy transformers imports isolated from modern Hugging Face.
set -euo pipefail
root=data/oscar_deps
fetch_archive() {
  local name=$1 repo=$2 revision=$3
  if [ ! -d "$root/$name" ]; then
    mkdir -p "$root"
    curl -fL --retry 3 "https://codeload.github.com/$repo/tar.gz/$revision" -o "data/legacy_$name.tar.gz"
    mkdir -p "$root/$name.part"
    tar -xzf "data/legacy_$name.tar.gz" -C "$root/$name.part" --strip-components 1
    mv "$root/$name.part" "$root/$name"
  fi
}
fetch_archive transformers huggingface/transformers 067923d3267325f525f4e46f357360c191ba562e
fetch_archive coco_caption LuoweiZhou/coco-caption de6f385503ac9a4305a1dcdc39c02312f9fa13fc
touch "$root/transformers/__init__.py"
