"""The reference half of the GEM-4 native LIBERO binding's parity check: upstream's own LIBERO evaluation
(``LIBEROSimRobot._wrap_obs`` and ``XVLAAdapterPolicy``) on observations as Halo's LIBERO server records them, written
as JSON. A stub forward answering a fixed normalized chunk gives upstream's batch and decoded actions with no weights,
on the CPU; ``--forward`` runs the release itself. It runs in upstream's pinned environment, upstream's ``src`` and this
repository on ``PYTHONPATH``, and reads only local files; ``--synthetic`` writes the fixture
``tests/cpu/robotics/test_gem4_native_libero.py`` reads."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from vla_project.data.normalization import q99_stats_from_block
from vla_project.data.transforms.image import SiglipImageTransform
from vla_project.data.transforms.language import GemmaPromptTokenizer
from vla_project.policies.xvla_adapter_policy import XVLAAdapterPolicy
from vla_project.robots.sim_robot import LIBEROSimRobot

from tests.common.gem4_libero_evaluation import pooled_pixels, synthetic_libero_render
from tests.gpu.models.gem4_upstream_reference import build_upstream_policy

# LIBERO's scene and wrist cameras, in the order Halo's server records them; upstream's raw observation keys each one
# with an ``_image`` suffix.
CAMERAS = ("agentview", "robot0_eye_in_hand")
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
SEED = 0
CHUNK = 8
RELEASE_DATA_KEYS = ("type", "dataset_name", "unnorm_key", "domain_id", "action_chunk_len")
RELEASE_STAT_KEYS = ("q01", "q99", "mask")
# The stub's gripper outputs, about upstream's 0.5 threshold.
STUB_GRIPPER = (1.3, 1.0, 0.9, 0.51, 0.5, 0.49, 0.0, -0.2)


class _ChunkStub(torch.nn.Module):
    """Stands in for VLAPolicy: one fp32 parameter, from which ``_build_batch`` reads the device and dtype, and a
    forward answering ``chunk`` whatever the batch."""

    def __init__(self, chunk: torch.Tensor):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1))
        self.chunk = chunk

    def forward(self, batch):
        return self.chunk[None], None


def _stub_chunk() -> torch.Tensor:
    chunk = np.random.RandomState(SEED).uniform(-1.2, 1.2, size=(CHUNK, 7)).astype(np.float32)
    chunk[:, 6] = STUB_GRIPPER
    return torch.from_numpy(chunk)


def _stored_frames(record: dict, synthetic: bool) -> dict[str, np.ndarray]:
    """Each camera's frame as Halo stores it: MuJoCo's render with its rows flipped."""
    if synthetic:
        return {camera: np.ascontiguousarray(synthetic_libero_render(i)[::-1]) for i, camera in enumerate(CAMERAS)}
    return {camera: np.asarray(Image.open(record["frame_files"][camera]).convert("RGB")) for camera in CAMERAS}


def _evaluate(policy: XVLAAdapterPolicy, record: dict, frames: dict[str, np.ndarray]) -> dict:
    robot = LIBEROSimRobot("unused", record["suite"], record["task_id"], image_size=frames[CAMERAS[0]].shape[0])
    robot._language = record["instruction"]
    raw = {f"{camera}_image": np.ascontiguousarray(frames[camera][::-1]) for camera in CAMERAS}
    raw.update({key: np.asarray(record["state"][key], dtype=np.float64) for key in STATE_KEYS})
    observation = robot._wrap_obs(raw)
    batch = policy._build_batch(observation)
    policy.reset()
    actions = [policy.select_action(observation).tolist() for _ in range(CHUNK)]
    return {
        "proprio_raw": observation["proprio"].tolist(),
        "language": observation["language"],
        "proprio": batch["proprio"][0].float().tolist(),
        "prompt_input_ids": batch["prompt_input_ids"][0].tolist(),
        "prompt_attention_mask": batch["prompt_attention_mask"][0].tolist(),
        "domain_id": int(batch["domain_id"][0]),
        "scene_image": pooled_pixels(batch["scene_image"][0]),
        "wrist_image": pooled_pixels(batch["wrist_image"][0]),
        "actions": actions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--release", type=Path, required=True, help="directory holding the release's meta.json")
    parser.add_argument("--gemma", type=Path, required=True, help="google/gemma-4-E2B snapshot: config + tokenizer")
    parser.add_argument("--observations", type=Path, required=True, help="observations.json of recorded LIBERO starts")
    parser.add_argument("--synthetic", action="store_true", help="read stand-in renders in place of the recorded ones")
    parser.add_argument("--forward", action="store_true", help="run the release's own forward on CUDA in bf16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((args.release / "meta.json").read_text())
    data = meta["cfg"]["data"]
    stats = meta["norm_stats"][data["unnorm_key"]]
    if args.forward:
        model, _ = build_upstream_policy(args.release, args.gemma, torch.bfloat16, torch.device("cuda"))
    else:
        model = _ChunkStub(_stub_chunk())
    policy = XVLAAdapterPolicy(
        model,
        GemmaPromptTokenizer(model_name=str(args.gemma), max_len=meta["cfg"]["model"]["prompt_max_len"]),
        SiglipImageTransform(size=224, training=False),
        q99_stats_from_block(stats["action"]),
        action_chunk_len=data["action_chunk_len"],
        domain_id=data["domain_id"],
        proprio_stats=q99_stats_from_block(stats["proprio"]),
    )
    records = json.loads(args.observations.read_text())["observations"]
    cases = []
    for record in records:
        case = {key: record[key] for key in ("suite", "task_id", "init_state_id", "instruction", "state")}
        if not args.synthetic:
            case["frames"] = record["frames"]
        cases.append({**case, **_evaluate(policy, record, _stored_frames(record, args.synthetic))})
        print(json.dumps({key: case[key] for key in ("suite", "task_id", "init_state_id")}), flush=True)
    # The entries of meta.json a LIBERO binding reads.
    release = {
        "cfg": {"data": {key: data[key] for key in RELEASE_DATA_KEYS}},
        "norm_stats": {
            data["unnorm_key"]: {
                block: {key: value for key, value in stats[block].items() if key in RELEASE_STAT_KEYS}
                for block in ("action", "proprio")
            }
        },
    }
    reference = {
        "release": release,
        "frames": "synthetic" if args.synthetic else "recorded",
        "forward": "release bf16 cuda" if args.forward else "stub",
        "stub_chunk": None if args.forward else _stub_chunk().tolist(),
        "cases": cases,
    }
    args.output.write_text(json.dumps(reference) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
