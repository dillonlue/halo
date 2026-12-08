"""Every chat family the policy loader accepts has its tool-call syntax, and no other family does."""

from typing import get_args

import pytest

from halo.robotics.rollouts.policy_loading import _TOOL_SYNTAX, ChatFamily


def test_every_chat_family_has_its_tool_call_syntax():
    assert set(_TOOL_SYNTAX) == set(get_args(ChatFamily))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
