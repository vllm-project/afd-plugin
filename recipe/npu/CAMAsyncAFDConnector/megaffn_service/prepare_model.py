# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the afd-plugin project
"""Create a three-target-layer view; retain all mtp weights, never rewrite tensors."""
import argparse
import json
from pathlib import Path
import re

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
source = args.checkpoint.resolve()
output = args.output.resolve()
# Refuse to overwrite a checkpoint or an existing experiment.
output.mkdir(parents=True, exist_ok=False)
config = json.loads((source / "config.json").read_text())
assert config["n_routed_experts"] == 256 and config["swiglu_limit"] == 10
assert config["expert_dtype"] == "fp4"
original_layers = config["num_hidden_layers"]
config["compress_ratios"] = config["compress_ratios"][:3] + config["compress_ratios"][original_layers:]
# The reduced target exposes layers 0/1/2 to the unchanged draft stack.
config["dspark_target_layer_ids"] = [0, 1, 2]
config["num_hidden_layers"] = 3
config["num_hash_layers"] = min(config["num_hash_layers"], 3)
# Retain target compression values and the complete draft compression suffix.
(output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
index = json.loads((source / "model.safetensors.index.json").read_text())
selected = {}
for key, filename in index["weight_map"].items():
    match = re.match(r"(?:model\.)?layers\.(\d+)\.", key)
    if match is None or int(match.group(1)) < 3:
        selected[key] = filename
# Original total_size describes the full checkpoint, not this selected view.
index = {"metadata": {}, "weight_map": selected}
(output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
for name in sorted(set(selected.values())):
    target = source / name
    if not target.is_file():
        raise FileNotFoundError(target)
    (output / name).symlink_to(target)
for pattern in ("tokenizer*", "special_tokens_map.json", "generation_config.json", "*.model"):
    for target in source.glob(pattern):
        if target.is_file() and not (output / target.name).exists():
            (output / target.name).symlink_to(target)
print(json.dumps(dict(model=str(output), selected_tensors=len(selected),
                     shards=len(set(selected.values())), target_layers=3)))
