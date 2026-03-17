from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

NO_OP_CARD_INDEX = -1


@dataclass(frozen=True)
class PlayCardAction:
    card_index: int
    lane: int = 0
    x_bucket: int = 0

    @property
    def is_noop(self) -> bool:
        return self.card_index == NO_OP_CARD_INDEX

    @classmethod
    def noop(cls) -> "PlayCardAction":
        return cls(card_index=NO_OP_CARD_INDEX, lane=0, x_bucket=0)


def parse_action(value: Any) -> PlayCardAction:
    if value is None:
        return PlayCardAction.noop()
    if isinstance(value, PlayCardAction):
        return value
    if isinstance(value, Mapping):
        return PlayCardAction(
            card_index=int(value.get("card_index", NO_OP_CARD_INDEX)),
            lane=int(value.get("lane", 0)),
            x_bucket=int(value.get("x_bucket", 0)),
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return PlayCardAction.noop()
        if len(value) == 1:
            return PlayCardAction(card_index=int(value[0]), lane=0, x_bucket=0)
        if len(value) == 2:
            return PlayCardAction(card_index=int(value[0]), lane=int(value[1]), x_bucket=0)
        return PlayCardAction(
            card_index=int(value[0]),
            lane=int(value[1]),
            x_bucket=int(value[2]),
        )
    if isinstance(value, int):
        return PlayCardAction(card_index=value, lane=0, x_bucket=0)
    raise TypeError(f"Unsupported action type: {type(value)!r}")
