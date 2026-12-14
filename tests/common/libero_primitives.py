"""LIBERO primitives built on the fake halo-libero server: a synthetic LeRobot set of one suite ingested into a store,
and build_libero_primitives.py run over its benchmark task 9, the pick and place the fake serves, from the fake's init
states 2 to 7. The fake draws random joint positions, which the Panda's limits would refuse, so the build reads them
as unbounded."""

from pathlib import Path

import pytest

from halo.robotics.datasets import libero_primitives
from tests.common.lerobot_libero import ingest_lerobot_libero
from tests.common.repo import load_script_module

BUILD = load_script_module("scripts/before_training/build_libero_primitives.py")
# Each suite's benchmark task 9, the one task of the synthetic sets the fake serves.
FAKE_PICK_PLACE = {
    "libero_object": "pick_up_the_orange_juice_and_place_it_in_the_basket",
    "libero_spatial": "pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
}
SUITE = "libero_object"
CHUNK = 4
# Frames of the synthetic set, which the primitives share.
SIDE = 16


def build_fake_primitives(root: Path, url: str, monkeypatch: pytest.MonkeyPatch, *flags: str) -> dict[str, Path]:
    """The ingested set's manifests and the primitives built from its demonstrations on the fake at ``url``, which must
    never succeed, into ``root/primitives``; ``flags`` add to the build's. Returns the demonstrations' ``train`` and
    ``validation`` manifests and the primitives' ``train`` manifest."""
    _, manifests = ingest_lerobot_libero(
        root, SUITE, frame_shape=(SIDE, SIDE, 3), lengths=(60,), one_grasp=True, episodes_per_task=4
    )
    monkeypatch.setattr(libero_primitives, "PANDA_JOINT_LIMITS_RAD", ((-1e9, 1e9),) * 7)
    arguments = ["--store", str(root / "store"), "--manifest", str(manifests["train"])]
    arguments += ["--out", str(root / "primitives"), "--sim-endpoints", url, "--tasks", FAKE_PICK_PLACE[SUITE]]
    arguments += ["--init-states", "2-7", "--chunk-steps", str(CHUNK), "--splits", "train=1.0", *flags]
    assert BUILD.main(arguments) == 0
    return {**manifests, "primitives": root / "primitives" / "manifests" / SUITE / "train.json"}
