"""Prepare the two pinned experts for the separate, stock 20-token evaluation."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

PARENT = "princeton-halo/libero-flow-expert-sft-checkpoints"
PARENT_REV = "19f57dd9abb18ffbef6038df82c0122c817a8a82"
SELECTED = "princeton-halo/gem4-vla-libero-spatial-grpo"
SELECTED_REV = "9729a83a68325392e475779e4bff672dd421e0a1"
NAMES = ("conditioning.json", "config.json", "flow_heads.safetensors")


def prepare(destination: Path, *, original: bool = False) -> None:
    """Use the same conditioning record for both arms, with the original or stock prompt length."""
    hashes = json.loads((Path(__file__).parent / "evidence/gem4/spatial-evaluation.json").read_text())[
        "checkpoint_sha256"
    ]
    parent = {f: Path(hf_hub_download(PARENT, "gemma-4-sft/expert-8000/" + f, revision=PARENT_REV)) for f in NAMES}
    selected = {f: Path(hf_hub_download(SELECTED, f, revision=SELECTED_REV)) for f in NAMES}
    settings = json.loads(selected["conditioning.json"].read_text())
    if settings.pop("prompt_max_len") != 64 or settings != json.loads(parent["conditioning.json"].read_text()):
        raise ValueError("Expected only a prompt cap difference in the two conditioning records")
    if parent["config.json"].read_bytes() != selected["config.json"].read_bytes():
        raise ValueError("Expert architectures differ")
    for stage, files in (("sft", parent), ("grpo", selected)):
        with files["flow_heads.safetensors"].open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[stage]:
                raise ValueError(f"Unexpected weights for {stage}")
    destination.mkdir(parents=True, exist_ok=False)
    for stage, files in (("sft", parent), ("grpo", selected)):
        arm = destination / stage
        arm.mkdir()
        for name in NAMES:
            metadata = selected if original else parent
            source = files if name == "flow_heads.safetensors" else metadata
            shutil.copyfile(source[name], arm / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New external directory for the two evaluation copies")
    prepare(parser.parse_args().destination)
