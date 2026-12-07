"""Actions as text a language model writes: each action is one line of integer bins, one per dimension, between
``<actions>`` and ``</actions>``. Bin ``b`` of ``B`` decodes to ``2b/(B-1) - 1``, so encoding then decoding moves an
action by at most ``1/(B-1)`` per dimension. A ``sign`` component (gripper, control mode) also keeps its side of 0,
which can cost it one more bin."""

import re
from dataclasses import dataclass

import numpy as np

from halo.robotics.schema import ActionSpec

_BLOCK = re.compile(r"<actions>\s*(.*?)\s*</actions>", re.S)


@dataclass(frozen=True)
class DecodedActions:
    """``actions`` is ``[k, dim]`` when ``error`` is None; otherwise empty, and ``error`` says what was malformed."""

    actions: np.ndarray
    error: str | None


class ActionTokenCodec:
    def __init__(self, action_spec: ActionSpec, *, bins: int = 256, max_actions: int = 16):
        if bins < 2 or max_actions < 1:
            raise ValueError("ActionTokenCodec needs at least 2 bins and 1 action per block")
        if action_spec.low != (-1.0,) * action_spec.dim or action_spec.high != (1.0,) * action_spec.dim:
            raise ValueError(f"{action_spec.name} is not bounded by [-1, 1]; the bins cover exactly that interval")
        self.action_spec = action_spec
        self.bins = bins
        self.max_actions = max_actions
        self._sign_columns = [i for c in action_spec.components if c.unit == "sign" for i in range(c.start, c.stop)]

    def encode(self, actions: np.ndarray) -> str:
        chunk = np.atleast_2d(np.asarray(actions, dtype=np.float64))
        if chunk.shape[1] != self.action_spec.dim or not 1 <= len(chunk) <= self.max_actions:
            raise ValueError(f"expected 1 to {self.max_actions} rows of {self.action_spec.dim}, got {chunk.shape}")
        for row in chunk:
            self.action_spec.validate_action(row)
        indices = np.clip(np.rint((chunk + 1.0) / 2.0 * (self.bins - 1)), 0, self.bins - 1).astype(int)
        # A sign component's side of 0 picks the controller's branch (base mode, close); 0 has no bin when B is even.
        signs, positive = indices[:, self._sign_columns], chunk[:, self._sign_columns] > 0
        decoded_positive = signs * 2 > self.bins - 1
        indices[:, self._sign_columns] = signs + (positive & ~decoded_positive) - (~positive & decoded_positive)
        lines = "\n".join(" ".join(str(i) for i in row) for row in indices)
        return f"<actions>\n{lines}\n</actions>"

    def decode(self, text: str) -> DecodedActions:
        empty = np.zeros((0, self.action_spec.dim))
        blocks = _BLOCK.findall(text)
        if len(blocks) != 1:
            return DecodedActions(empty, f"expected one <actions> block, found {len(blocks)}")
        rows = [line.split() for line in blocks[0].splitlines() if line.strip()]
        if not 1 <= len(rows) <= self.max_actions:
            return DecodedActions(empty, f"expected 1 to {self.max_actions} action lines, found {len(rows)}")
        decoded = []
        widest = len(str(self.bins - 1))
        for number, row in enumerate(rows):
            # isdigit alone admits characters int() refuses, such as a superscript two.
            if len(row) != self.action_spec.dim or not all(token.isascii() and token.isdigit() for token in row):
                return DecodedActions(
                    empty, f"line {number} is not {self.action_spec.dim} integers: {' '.join(row)!r}"
                )
            # Measured before int(), which refuses a token past 4300 digits.
            if any(len(token.lstrip("0")) > widest or int(token) >= self.bins for token in row):
                return DecodedActions(empty, f"line {number} has a bin above {self.bins - 1}")
            decoded.append(np.array([int(token) for token in row]) / (self.bins - 1) * 2.0 - 1.0)
        return DecodedActions(np.stack(decoded), None)
