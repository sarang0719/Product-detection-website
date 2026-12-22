#!/usr/bin/env bash
set -eu
mkdir -p data/{blip,dino}
download() {
  if [ ! -s "$2" ]; then
    curl -fL --retry 3 "https://huggingface.co/$1" -o "$2.part"
    mv "$2.part" "$2"
  fi
}
for f in config.json preprocessor_config.json tokenizer_config.json vocab.txt tokenizer.json special_tokens_map.json pytorch_model.bin; do
  download "Salesforce/blip-image-captioning-base/resolve/main/$f" "data/blip/$f"
done
for f in model.safetensors config.json; do
  download "facebook/dinov2-small/resolve/main/$f" "data/dino/$f"
done
download datasets/jxie/flickr8k/resolve/main/data/train-00000-of-00002-2f8f6bfa852eac4b.parquet data/train.parquet
download datasets/jxie/flickr8k/resolve/main/data/test-00000-of-00001-42a2661d12c73e48.parquet data/test.parquet
