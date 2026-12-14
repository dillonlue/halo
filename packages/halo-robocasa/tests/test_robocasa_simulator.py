"""RoboCasaSimulator's request checks that run before RoboCasa does anything, so they need no kitchen assets."""

import pytest
from halo_robocasa.robocasa_simulator import RoboCasaSimulator
from halo_simulator_server.protocol import EpisodeRequest, ProtocolError


def test_a_video_request_is_refused_by_a_server_started_without_a_video_dir():
    """Without the refusal the episode records frames and its close returns no video, silently."""
    request = EpisodeRequest(
        episode_id="ep-0",
        task="CloseFridge",
        scene_split="pretrain",
        seed=3,
        horizon=5,
        cameras=("robot0_eye_in_hand",),
        image_height=4,
        image_width=5,
        scene=None,
        state_keys=("robot0_base_pos",),
        record_video=True,
    )
    # No environment: the check must come before the simulator touches RoboCasa.
    simulator = object.__new__(RoboCasaSimulator)
    simulator.simulator_key, simulator._video_dir = request.simulator_key, None
    with pytest.raises(ProtocolError, match="--video-dir"):
        simulator.start(request)
