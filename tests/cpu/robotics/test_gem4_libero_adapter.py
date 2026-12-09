"""The LIBERO adapter: the LIBERO-Object release run as trained on PandaOmron, its domain row and statistics read
from meta.json before the release loads ungrown; the 7-D mean chunk becomes PandaOmron's action, the proprio is
LIBERO's, frames turn to the run's orientation and resize as upstream's evaluation does, the instruction loses its
period; collect_rollouts.py refuses what the adapter cannot run before any model loads, feedback for GEM-4 through
either adapter included, records each adapter with its cameras, and keeps one adapter per store."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import InterpolationMode

from halo.robotics.artifacts import TrajectoryStore
from halo.robotics.frames import orient_frame
from halo.robotics.policies.gem4.libero import (
    LIBERO_OBJECT_BASE_POSITION,
    LiberoRelease,
    libero_gripper_command,
    libero_instruction,
    libero_proprio,
    libero_to_panda_omron,
)
from halo.robotics.policies.gem4.model import Gem4Policy
from halo.robotics.policies.gem4.normalization import BoundsQ99, denormalize
from halo.robotics.policies.gem4.processing import build_gem4_batch, preprocess_frames
from halo.robotics.policies.gem4.robocasa import PANDA_OMRON_ACTION_NORMALIZED, panda_omron_proprio, quat_to_axis_angle
from halo.robotics.policies.gem4.robot_policy import Gem4RobotPolicy
from halo.robotics.policies.policy_base import DecisionContext
from halo.robotics.robocasa import ROBOCASA_STATE_KEYS
from halo.robotics.rollouts import policy_loading
from halo.robotics.rollouts.policy_loading import load_gem4_libero_policy, write_gem4_bounds
from tests.common.gem4_policy import PROMPT_WORDS, build_tiny_robocasa_gem4, libero_tiny_gem4_config
from tests.common.gem4_rollouts import build_rollout_source
from tests.common.repo import load_script_module
from tests.common.robot_episodes import build_policy_rollout
from tests.common.tiny_models import word_level_tokenizer

SCRIPT = load_script_module("scripts/robocasa/collect_rollouts.py")
# takaki99/GEM-4-FT-libero-object@2514a287 meta.json, the entries the adapter reads.
RELEASE_META = {
    "cfg": {
        "data": {
            "dataset_name": "libero_object_no_noops",
            "unnorm_key": "libero_object_no_noops",
            "domain_id": 11,
            "action_chunk_len": 8,
        }
    },
    "norm_stats": {
        "libero_object_no_noops": {
            "action": {
                "q01": [
                    -0.5383928418159485,
                    -0.8758928775787354,
                    -0.9375,
                    -0.06964285671710968,
                    -0.11678571254014969,
                    -0.15964286029338837,
                    0.0,
                ],
                "q99": [
                    0.8464285731315613,
                    0.84375,
                    0.9375,
                    0.08142857253551483,
                    0.14892856776714325,
                    0.0867857113480568,
                    1.0,
                ],
                "mask": [True, True, True, True, True, True, False],
            },
            "proprio": {
                "q01": [
                    -0.14911890715360643,
                    -0.25978428691625594,
                    0.009925739830359817,
                    2.7545341420173646,
                    -1.3996034812927245,
                    -0.6867720144987106,
                    0.008197814421728254,
                    -0.04015838988125324,
                ],
                "q99": [
                    0.09063626825809479,
                    0.29066365867853167,
                    0.3370887073874472,
                    3.2611824750900267,
                    0.32092821151018125,
                    0.4037663781642913,
                    0.039891827926039694,
                    -0.009106044843792932,
                ],
            },
        }
    },
}
RELEASE_DOMAIN = 11
# What each rollout's provenance records for a run on each adapter at the default cameras and orientation.
ROBOCASA_ROW_ADAPTER = {
    "adapter": "robocasa",
    "domain_id": 13,
    "scene_camera": "robot0_agentview_left",
    "wrist_camera": "robot0_eye_in_hand",
}
LIBERO_ADAPTER = {
    **ROBOCASA_ROW_ADAPTER,
    "adapter": "libero",
    "domain_id": RELEASE_DOMAIN,
    "scene_orientation": "mirror",
    "wrist_orientation": "mirror",
    "frame_size": 224,
}
# The release's training data spans 2.29..3.40 in the proprio's axis-angle x (meta.json proprio min and max).
LIBERO_AXIS_ANGLE_X = (2.289, 3.401)
# CloseCabinet's first state in the frozen diagnostic cohort (seed 0): the base yawed 90 degrees in the kitchen.
RECORDED_START = {
    "robot0_base_pos": (2.951345, -0.796878, 0.7),
    "robot0_base_quat": (0.0, 0.0, 0.707107, 0.707107),
    "robot0_base_to_eef_pos": (0.242022, 0.003083, 0.594209),
    "robot0_base_to_eef_quat": (-0.989891, -0.029498, -0.130615, 0.046744),
    "robot0_gripper_qpos": (0.020581, -0.020486),
}


def _state(values: dict) -> torch.Tensor:
    return torch.tensor([v for key in ROBOCASA_STATE_KEYS for v in values[key]], dtype=torch.float64)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of xyzw quaternions."""
    (ax, ay, az, aw), (bx, by, bz, bw) = a, b
    return torch.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _upstream_gripper(gripper: np.ndarray) -> np.ndarray:
    """vla_project XVLAAdapterPolicy's native gripper command, transcribed."""
    binary = np.sign(2.0 * gripper - 1.0)
    return -np.where(binary == 0, -1.0, binary)


def _upstream_pixels(frame: np.ndarray) -> torch.Tensor:
    """vla_project XVLAAdapterPolicy._np_image_to_chw of a frame as given, transcribed."""
    pixels = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255.0
    if pixels.shape[1:] != (224, 224):
        pixels = F.interpolate(pixels[None], size=(224, 224), mode="bicubic", antialias=True)[0].clamp(0.0, 1.0)
    transform = T.Compose(
        [
            T.Resize(248, interpolation=InterpolationMode.BICUBIC, antialias=True),
            T.CenterCrop(224),
            T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    return transform(pixels)


def _upstream_eval_pixels(rendered: np.ndarray) -> torch.Tensor:
    """vla_project LIBEROSimRobot's 180-degree rotation of a rendered frame, then XVLAAdapterPolicy._np_image_to_chw."""
    return _upstream_pixels(rendered[::-1, ::-1])


@pytest.fixture
def release_dir(tmp_path):
    directory = tmp_path / "release"
    directory.mkdir()
    (directory / "meta.json").write_text(json.dumps(RELEASE_META))
    (directory / "model.pt").write_bytes(b"")
    return directory


@pytest.fixture
def release_loads(monkeypatch):
    """Every load of the release's weights, each a tiny model of its shapes; the list of their keyword arguments."""
    calls = []

    def fake_load_release(path, **kwargs):
        calls.append(kwargs)
        torch.manual_seed(0)
        return Gem4Policy(libero_tiny_gem4_config()).eval(), RELEASE_META

    monkeypatch.setattr(policy_loading, "load_release", fake_load_release)
    monkeypatch.setattr(
        policy_loading, "load_gem4_tokenizer", lambda *_args, **_kwargs: word_level_tokenizer(PROMPT_WORDS)
    )
    return calls


@pytest.fixture
def load_adapter(release_loads, release_dir, tmp_path):
    """Loads the adapter's policy and worker from the release directory at a scene orientation; returns them with a
    demonstration whose observations they decide on and the release loads."""
    store, demonstration = build_rollout_source(tmp_path)

    def load(orientation):
        policy, worker = load_gem4_libero_policy(
            str(release_dir), store.images, device="cpu", scene_orientation=orientation
        )
        return policy, worker, demonstration, release_loads

    return load


@pytest.fixture
def loaded(load_adapter):
    return load_adapter("mirror")


def _decide(policy, worker, observation, instruction="close the cabinet door."):
    prepared = policy.prepare(DecisionContext(instruction=instruction, observations=(observation,)))
    raw = worker.act_batch([prepared.payload], {"temperature": 0.0})[0]
    return prepared, raw, policy.interpret(prepared, raw, policy_version=0, sampling={"temperature": 0.0})


def test_the_release_runs_ungrown_on_its_own_domain_and_statistics(loaded, tmp_path):
    policy, worker, demonstration, calls = loaded
    stats = RELEASE_META["norm_stats"]["libero_object_no_noops"]
    assert policy.domain_id == RELEASE_DOMAIN
    assert policy.action_bounds == BoundsQ99.from_stats_block(stats["action"])
    assert policy.proprio_bounds == BoundsQ99.from_stats_block(stats["proprio"])
    assert calls and all(call.get("extra_action_dim", 0) == 0 for call in calls)
    assert worker.model.config.num_domains == 13 and worker.model.extra_action_decoder is None
    prepared, _, _ = _decide(policy, worker, demonstration.transitions[0].observation)
    assert prepared.payload["domain_id"] == RELEASE_DOMAIN
    assert policy.embodiment_adapter["adapter"] == "libero"
    assert policy.embodiment_adapter["domain_id"] == RELEASE_DOMAIN
    fine_tune = tmp_path / "fine-tune"
    fine_tune.mkdir()
    with pytest.raises(ValueError, match="not a release directory"):
        load_gem4_libero_policy(str(fine_tune), policy.images, device="cpu", scene_orientation="mirror")
    other_suite = json.loads(json.dumps(RELEASE_META))
    other_suite["cfg"]["data"]["dataset_name"] = "libero_spatial_no_noops"
    with pytest.raises(ValueError, match="floor arena"):
        LiberoRelease.from_meta(other_suite)


def test_the_mean_chunk_denormalizes_with_the_release_statistics(loaded):
    policy, *_ = loaded
    stats = RELEASE_META["norm_stats"]["libero_object_no_noops"]["action"]
    raw = {"actions": [[1.0] * 6 + [1.0], [-1.0] * 6 + [0.0]], "log_probs": None}
    output = policy.interpret(None, raw, policy_version=0, sampling={"temperature": 0.0})
    q99 = torch.tensor(stats["q99"][:6], dtype=torch.float32).double()
    q01 = torch.tensor(stats["q01"][:6], dtype=torch.float32).double()
    torch.testing.assert_close(torch.tensor(output.action_chunk[0][:6], dtype=torch.float64), q99, rtol=0, atol=1e-7)
    torch.testing.assert_close(torch.tensor(output.action_chunk[1][:6], dtype=torch.float64), q01, rtol=0, atol=1e-7)
    assert output.policy_actions is None and output.action_log_probs is None


@pytest.mark.parametrize("yaw_degrees", [0.0, 90.0, 180.0])
def test_the_chunk_runs_unrotated_with_the_base_held_whatever_the_base_pose(loaded, yaw_degrees):
    policy, worker, demonstration, _ = loaded
    half = math.radians(yaw_degrees) / 2
    yawed = {**RECORDED_START, "robot0_base_quat": (0.0, 0.0, math.sin(half), math.cos(half))}
    # Inside the release's range once shifted, so a proprio that read the base position would not clip it away.
    yawed["robot0_base_pos"] = (yaw_degrees / 100, 0.1, 0.7)
    observation = dataclasses.replace(demonstration.transitions[0].observation, state=yawed)
    prepared, raw, output = _decide(policy, worker, observation)
    chunk = torch.tensor(output.action_chunk, dtype=torch.float64)
    assert chunk.shape == (8, 12)
    expected = denormalize(torch.tensor(raw["actions"], dtype=torch.float32), policy.action_bounds).double()
    assert torch.equal(chunk[:, :6], expected[:, :6])
    assert torch.equal(chunk[:, 7:], torch.tensor([0.0, 0.0, 0.0, 0.0, -1.0]).double().expand(8, -1))
    reference = dataclasses.replace(observation, state=RECORDED_START)
    assert (
        prepared.payload["proprio"]
        == policy.prepare(DecisionContext(instruction="close the cabinet door.", observations=(reference,))).payload[
            "proprio"
        ]
    )


def test_the_gripper_command_is_upstream_s():
    outputs = np.array([1.3, 1.0, 0.9, 0.51, 0.5, 0.49, 0.0, -0.2], dtype=np.float32)
    commands = libero_gripper_command(torch.from_numpy(outputs)).numpy()
    np.testing.assert_array_equal(commands, _upstream_gripper(outputs))
    np.testing.assert_array_equal(commands[[1, 4, 6]], [-1.0, 1.0, 1.0])
    actions = torch.zeros(len(outputs), 7, dtype=torch.float64)
    actions[:, 6] = torch.from_numpy(outputs.astype(np.float64))
    np.testing.assert_array_equal(libero_to_panda_omron(actions)[:, 6].numpy(), _upstream_gripper(outputs))
    with pytest.raises(ValueError, match="7-D"):
        libero_to_panda_omron(torch.zeros(2, 12))


def test_proprio_is_libero_s_in_libero_s_frames():
    state = _state(RECORDED_START)
    proprio = libero_proprio(state)
    expected_position = torch.tensor(RECORDED_START["robot0_base_to_eef_pos"], dtype=torch.float64)
    torch.testing.assert_close(
        proprio[:3], expected_position + torch.tensor(LIBERO_OBJECT_BASE_POSITION, dtype=torch.float64)
    )
    quat = torch.tensor(RECORDED_START["robot0_base_to_eef_quat"], dtype=torch.float64)
    torch.testing.assert_close(proprio[3:6], quat_to_axis_angle(-quat))
    assert LIBERO_AXIS_ANGLE_X[0] < proprio[3] < LIBERO_AXIS_ANGLE_X[1]
    assert panda_omron_proprio(state)[3] < 0
    assert torch.equal(proprio[6:], torch.tensor(RECORDED_START["robot0_gripper_qpos"], dtype=torch.float64))
    moved = _state({**RECORDED_START, "robot0_base_pos": (0.0, 3.0, 0.7), "robot0_base_quat": (0.0, 0.0, 1.0, 0.0)})
    assert torch.equal(libero_proprio(moved), proprio)


@pytest.mark.parametrize("yaw", [-0.8, -0.1, 0.0, 0.3, 1.0])
@pytest.mark.parametrize("tilt", [-0.25, -0.05, 0.0, 0.05, 0.25])
def test_either_sign_of_a_downward_gripper_s_quaternion_reads_as_libero_s(yaw, tilt):
    """A gripper pointing down, rotated pi + tilt about x then yawed: RoboCasa's w >= 0 quaternion and LIBERO's
    x >= 0 one are the same rotation and give the same proprio, in the release's range."""
    about_z = torch.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], dtype=torch.float64)
    about_x = torch.tensor([math.sin((math.pi + tilt) / 2), 0.0, 0.0, math.cos((math.pi + tilt) / 2)])
    quat = _quat_mul(about_z, about_x.double())
    robocasa = quat if quat[3] >= 0 else -quat
    libero = quat if quat[0] >= 0 else -quat
    proprios = [
        libero_proprio(_state({**RECORDED_START, "robot0_base_to_eef_quat": tuple(q.tolist())}))
        for q in (robocasa, libero)
    ]
    torch.testing.assert_close(proprios[0], proprios[1], rtol=0, atol=1e-12)
    torch.testing.assert_close(proprios[0][3:6], quat_to_axis_angle(libero), rtol=0, atol=1e-12)
    assert LIBERO_AXIS_ANGLE_X[0] < proprios[0][3] < LIBERO_AXIS_ANGLE_X[1]


def test_mirroring_a_stored_frame_reproduces_libero_s_rotated_render(tmp_path):
    rendered = np.random.default_rng(0).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    stored = np.ascontiguousarray(rendered[::-1])  # the simulator flips MuJoCo's bottom-up rows
    assert np.array_equal(orient_frame(stored, "mirror"), rendered[::-1, ::-1])
    assert np.array_equal(orient_frame(stored, "raw"), rendered)
    assert np.array_equal(orient_frame(stored, "none"), stored)
    with pytest.raises(ValueError, match="unknown orientation"):
        orient_frame(stored, "rotate")
    path = tmp_path / "frame.png"
    Image.fromarray(stored).save(path)
    payload = {"scene_image": str(path), "wrist_image": str(path), "instruction": "close the door"}
    payload |= {"proprio": [0.0] * 8, "domain_id": RELEASE_DOMAIN, "frame_size": 224}
    payload["frame_orientations"] = {"scene_image": "raw", "wrist_image": "mirror"}
    prompt_max_len = libero_tiny_gem4_config().prompt_max_len
    batch = build_gem4_batch(word_level_tokenizer(PROMPT_WORDS), [payload], prompt_max_len)
    torch.testing.assert_close(batch["wrist_image"][0], _upstream_eval_pixels(rendered), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        batch["scene_image"][0], _upstream_eval_pixels(np.ascontiguousarray(rendered[::-1, ::-1])), rtol=0, atol=1e-6
    )
    with pytest.raises(ValueError, match="frame sizes"):
        build_gem4_batch(
            word_level_tokenizer(PROMPT_WORDS), [payload, {**payload, "frame_size": None}], prompt_max_len
        )


@pytest.mark.parametrize("orientation", ["mirror", "none", "raw"])
def test_the_adapter_s_payload_turns_and_resizes_its_frames_as_upstream(load_adapter, orientation):
    """The worker's pixels for an adapter decision are upstream's evaluation pixels of the wrist frame MuJoCo rendered,
    and upstream's transform of the stored scene frame turned to the run's orientation: mirrored as upstream, kept, or
    in MuJoCo's raw bottom-up rows."""
    policy, worker, demonstration, _ = load_adapter(orientation)
    decoded = {}
    worker.model.register_forward_pre_hook(lambda _module, _args, kwargs: decoded.update(kwargs), with_kwargs=True)
    prepared, _, _ = _decide(policy, worker, demonstration.transitions[0].observation)
    assert prepared.payload["frame_orientations"] == {"scene_image": orientation, "wrist_image": "mirror"}
    assert prepared.payload["frame_size"] == 224
    assert policy.embodiment_adapter["scene_orientation"] == orientation
    stored = {
        key: np.asarray(Image.open(prepared.payload[key]).convert("RGB")) for key in ("scene_image", "wrist_image")
    }
    scene = stored["scene_image"]
    turned = {"mirror": scene[:, ::-1], "none": scene, "raw": scene[::-1]}
    assert not any(np.array_equal(turned[orientation], turned[other]) for other in set(turned) - {orientation})
    torch.testing.assert_close(decoded["scene_image"][0], _upstream_pixels(turned[orientation]), rtol=0, atol=1e-6)
    rendered_wrist = stored["wrist_image"][::-1]
    torch.testing.assert_close(decoded["wrist_image"][0], _upstream_eval_pixels(rendered_wrist), rtol=0, atol=1e-6)


@pytest.mark.parametrize("size", [256, 224])
def test_frames_resize_to_224_first_as_upstream_evaluates(size):
    rendered = np.random.default_rng(1).integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    stored = np.ascontiguousarray(rendered[::-1, ::-1])
    pixels = preprocess_frames(torch.from_numpy(stored)[None], frame_size=224)[0]
    torch.testing.assert_close(pixels, _upstream_eval_pixels(rendered), rtol=0, atol=1e-6)
    direct = preprocess_frames(torch.from_numpy(stored)[None])[0]
    if size == 224:
        assert torch.equal(pixels, direct)
    else:
        assert (pixels - direct).abs().max() > 1e-2


def test_the_instruction_loses_one_trailing_period(loaded):
    policy, worker, demonstration, _ = loaded
    assert libero_instruction(" Close the cabinet door. ") == "Close the cabinet door"
    assert libero_instruction("wait..") == "wait."
    assert libero_instruction("turn on the stove") == "turn on the stove"
    prepared, _, _ = _decide(policy, worker, demonstration.transitions[0].observation, "Close the cabinet door.")
    assert prepared.payload["instruction"] == "Close the cabinet door"
    native = Gem4RobotPolicy(
        "gem4:x", policy.images, action_bounds=policy.action_bounds, proprio_bounds=policy.proprio_bounds
    )
    context = DecisionContext(
        instruction="Close the cabinet door.", observations=(demonstration.transitions[0].observation,)
    )
    assert native.prepare(context).payload["instruction"] == "Close the cabinet door."
    assert native.embodiment_adapter["adapter"] == "robocasa"


def test_a_sampled_chunk_is_refused(loaded):
    policy, *_ = loaded
    raw = {"actions": [[0.0] * 7], "log_probs": [[0.0] * 7]}
    with pytest.raises(ValueError, match="mean chunk"):
        policy.interpret(None, raw, policy_version=0, sampling={"temperature": 1.0})


def _argv(release_dir, store, *extra):
    return [
        "--policy",
        "gem4",
        "--model",
        str(release_dir),
        "--gem4-adapter",
        "libero",
        "--task",
        "CloseFridge",
        "--horizon",
        "10",
        "--sim-endpoints",
        "http://127.0.0.1:9",
        "--store",
        str(store),
        *extra,
    ]


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (("--gem4-bounds", "bounds.json", "--temperature", "0"), "drop --gem4-bounds"),
        (("--bounds-store", "s", "--bounds-manifest", "m", "--temperature", "0"), "drop --bounds-store"),
        ((), "mean chunk"),
        (("--temperature", "0.7"), "mean chunk"),
        (("--temperature", "0", "--gem4-scene-camera", "robot0_agentview_center"), "do not render"),
        (("--temperature", "0", "--revision", "2514a287"), "drop --revision"),
    ],
)
def test_collect_rollouts_refuses_what_the_adapter_cannot_run_before_loading(
    monkeypatch, release_dir, tmp_path, extra, match
):
    def no_load(*_args, **_kwargs):
        raise AssertionError("a refused run loads no policy")

    monkeypatch.setattr(SCRIPT, "load_gem4_libero_policy", no_load)
    monkeypatch.setattr(SCRIPT, "load_gem4_policy", no_load)
    with pytest.raises(SystemExit, match=match):
        SCRIPT.main(_argv(release_dir, tmp_path / "store", *extra))


@pytest.mark.parametrize("feedback", ["rule", "oracle"])
@pytest.mark.parametrize(
    ("policy_flags", "refused"),
    [
        (("--policy", "gem4"), "Gem4RobotPolicy"),
        (("--policy", "gem4", "--gem4-adapter", "libero"), "Gem4LiberoPolicy"),
        # A local checkpoint recording no prompt version needs the version named.
        (("--policy", "chat", "--prompt-version", "2"), None),
    ],
    ids=["gem4", "gem4-libero", "chat"],
)
def test_collect_rollouts_refuses_feedback_gem4_does_not_read_before_loading(
    monkeypatch, release_dir, tmp_path, policy_flags, refused, feedback
):
    """GEM-4's input holds no feedback through either adapter, so ``--feedback`` exits before any model loads, with a
    message and no traceback, as the script's other refusals do; a chat policy, whose prompt shows the latest
    correction, goes on to load."""

    class Loaded(Exception):
        pass

    def load(*_args, **_kwargs):
        raise Loaded

    for loader in ("load_chat_policy", "load_gem4_policy", "load_gem4_libero_policy"):
        monkeypatch.setattr(SCRIPT, loader, load)
    argv = [*policy_flags, "--model", str(release_dir), "--task", "CloseFridge", "--horizon", "10"]
    argv += ["--sim-endpoints", "http://127.0.0.1:9", "--store", str(tmp_path / "store")]
    argv += ["--temperature", "0", "--feedback", feedback]
    if refused is None:
        with pytest.raises(Loaded):
            SCRIPT.main(argv)
    else:
        remedy = "Give --feedback none, or a policy that shows feedback, such as --policy chat."
        with pytest.raises(
            SystemExit, match=f"--feedback {feedback}: the policy these flags load, {refused}, .*{remedy}"
        ):
            SCRIPT.main(argv)


def _reject(argv):
    args = SCRIPT.parse_args(argv)
    SCRIPT._reject_gem4_flags(args, SCRIPT._episode_specs(args, None), SCRIPT._rollout_settings(args, None))


def test_collect_rollouts_accepts_the_release_at_temperature_0_and_refuses_misplaced_flags(release_dir, tmp_path):
    _reject(_argv(release_dir, tmp_path / "store", "--temperature", "0", "--gem4-scene-orientation", "raw"))
    fine_tune = tmp_path / "fine-tune"
    fine_tune.mkdir()
    with pytest.raises(SystemExit, match="not the release's directory"):
        _reject(_argv(fine_tune, tmp_path / "store", "--temperature", "0"))
    native = [arg for arg in _argv(release_dir, tmp_path / "store") if arg not in ("--gem4-adapter", "libero")]
    with pytest.raises(SystemExit, match="give --gem4-adapter libero"):
        _reject([*native, "--gem4-scene-orientation", "raw"])
    chat = ["--policy", "chat", *native[2:]]
    with pytest.raises(SystemExit, match="give --policy gem4"):
        _reject([*chat, "--gem4-adapter", "libero"])
    with pytest.raises(SystemExit, match="give --policy gem4"):
        _reject([*chat, "--gem4-scene-camera", "robot0_agentview_right"])


def test_a_directory_without_meta_or_a_release_of_another_suite_is_refused_before_weights_load(
    release_loads, tmp_path
):
    images = TrajectoryStore(tmp_path / "store").images
    weights_only = tmp_path / "weights-only"
    weights_only.mkdir()
    (weights_only / "model.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="not a release directory"):
        load_gem4_libero_policy(str(weights_only), images, device="cpu", scene_orientation="mirror")
    with pytest.raises(SystemExit, match="not the release's directory"):
        _reject(_argv(weights_only, tmp_path / "store", "--temperature", "0"))
    other_suite = tmp_path / "libero-spatial"
    other_suite.mkdir()
    meta = json.loads(json.dumps(RELEASE_META))
    meta["cfg"]["data"]["dataset_name"] = "libero_spatial_no_noops"
    (other_suite / "meta.json").write_text(json.dumps(meta))
    (other_suite / "model.pt").write_bytes(b"")
    with pytest.raises(ValueError, match="floor arena"):
        load_gem4_libero_policy(str(other_suite), images, device="cpu", scene_orientation="mirror")
    assert release_loads == [], "a refused release loaded its weights"


def _gem4_argv(adapter: str, release_dir: Path, tmp_path: Path, *extra: str) -> list[str]:
    """collect_rollouts.py's flags for a CPU run on ``adapter``: the release through the LIBERO adapter, or a tiny
    RoboCasa fine-tune with a bounds file on RoboCasa's row."""
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    if adapter == "libero":
        return _argv(release_dir, store, "--temperature", "0", "--device", "cpu", *extra)
    checkpoint = build_tiny_robocasa_gem4(tmp_path / "fine-tune")
    action = BoundsQ99(q01=(-1.0,) * 12, q99=(1.0,) * 12, mask=PANDA_OMRON_ACTION_NORMALIZED)
    bounds = write_gem4_bounds(tmp_path, action, BoundsQ99(q01=(-1.0,) * 8, q99=(1.0,) * 8, mask=(True,) * 8))
    native = [arg for arg in _argv(checkpoint, store) if arg not in ("--gem4-adapter", "libero")]
    return [*native, "--gem4-bounds", str(bounds), "--device", "cpu", *extra]


@pytest.mark.parametrize(
    ("adapter", "extra", "recorded"),
    [
        ("libero", (), LIBERO_ADAPTER),
        ("libero", ("--gem4-scene-orientation", "none"), {**LIBERO_ADAPTER, "scene_orientation": "none"}),
        (
            "libero",
            ("--gem4-scene-orientation", "raw", "--gem4-scene-camera", "robot0_agentview_right"),
            {**LIBERO_ADAPTER, "scene_orientation": "raw", "scene_camera": "robot0_agentview_right"},
        ),
        ("robocasa", (), ROBOCASA_ROW_ADAPTER),
        (
            "robocasa",
            ("--gem4-scene-camera", "robot0_agentview_right"),
            {**ROBOCASA_ROW_ADAPTER, "scene_camera": "robot0_agentview_right"},
        ),
    ],
    ids=["libero", "libero-none", "libero-raw-right", "robocasa", "robocasa-right"],
)
def test_collect_rollouts_records_the_adapter_orientation_and_camera_its_flags_ask_for(
    release_loads, release_dir, tmp_path, adapter, extra, recorded
):
    """The policy collect_rollouts.py runs is of the class it resolved before loading, and carries its flags into the
    ``embodiment_adapter`` record every rollout's provenance copies, so two runs on different orientations or cameras
    are told apart."""
    args = SCRIPT.parse_args(_gem4_argv(adapter, release_dir, tmp_path, *extra))
    policy, _ = SCRIPT._policy(args, TrajectoryStore(args.store), SCRIPT._rollout_settings(args, None).sampling)
    assert type(policy) is SCRIPT._resolve_policy_class(args)
    assert policy.embodiment_adapter == recorded
    if adapter == "libero":
        assert policy.scene_orientation == recorded["scene_orientation"]
    assert policy.scene_camera == recorded["scene_camera"]


def test_collect_rollouts_refuses_a_store_holding_another_adapter_s_rollouts(
    monkeypatch, release_loads, release_dir, tmp_path
):
    class Collected(Exception):
        pass

    def collect(*_args):
        raise Collected

    monkeypatch.setattr(SCRIPT, "_collect", collect)
    store = TrajectoryStore(tmp_path / "store")
    rollout = build_policy_rollout(store.images, steps=2, chunk=1, success=True)
    store.write(dataclasses.replace(rollout, provenance={"embodiment_adapter": LIBERO_ADAPTER}))
    with pytest.raises(Collected):
        SCRIPT.main(_gem4_argv("libero", release_dir, tmp_path))
    with pytest.raises(SystemExit, match="another embodiment adapter"):
        SCRIPT.main(_gem4_argv("libero", release_dir, tmp_path, "--gem4-scene-orientation", "none"))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
