#!/usr/bin/env python3
"""Make the model directory vLLM 0.32 loads Qwen4-35B-A3B from.

vLLM 0.32 has the model code (qwen4_exp) but not the qwen4_moe config names of the checkpoint. The view is a
directory of symlinks to the downloaded snapshot plus a config.json with four names changed; nothing is copied.

  python scripts/make_qwen4_view.py SNAPSHOT_DIR VIEW_DIR
  (SNAPSHOT_DIR: e.g. ~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/<rev>)
"""
import json
import os
import sys

RENAME = {("architectures",): ["Qwen4ExpForConditionalGeneration"], ("model_type",): "qwen4_exp",
          ("text_config", "model_type"): "qwen4_exp_text", ("vision_config", "model_type"): "qwen4_exp_vision"}


def main(src, dst):
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name == "config.json":
            continue
        link = os.path.join(dst, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(src, name), link)
    cfg = json.load(open(os.path.join(src, "config.json")))
    for path, value in RENAME.items():
        d = cfg
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = value
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    assert os.path.isdir(os.path.join(dst, "tokenizer-compat")), "the snapshot has no tokenizer-compat directory"
    print("view ready:", dst)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
