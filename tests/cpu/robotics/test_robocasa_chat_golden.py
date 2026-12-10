"""RoboCasa's chat environment shows the engine and runs what the ``robocasa_chat_turns`` golden pins: each turn's
request, the actions each answer ran, the decisions and the episode's record, under action tokens and robot tools."""

import json

import pytest

from tests.common.goldens.robocasa_chat_turns import GOLDEN_PATH, render

GOLDEN = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_each_turn_and_its_actions_match_the_golden():
    assert json.loads(render()) == GOLDEN


def test_the_golden_holds_turns_that_ran_and_one_that_ended_the_episode():
    """Guards the comparison above: an episode that ran nothing would pin nothing."""
    for episode in GOLDEN.values():
        assert [decision["valid"] for decision in episode["decisions"]] == [True, True, False]
        assert episode["executed_actions"] and episode["termination"] == "invalid_action"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
