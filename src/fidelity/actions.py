from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

ActionKind = Literal["no_op", "play_card", "activate_hero"]


@dataclass(frozen=True)
class PlacementTile:
    x: int
    y: int


@dataclass(frozen=True)
class BattleAction:
    kind: ActionKind
    hand_slot: int = -1
    placement: PlacementTile | None = None
    entity_id: int = -1

    @property
    def is_noop(self) -> bool:
        return self.kind == "no_op"

    @classmethod
    def noop(cls) -> "BattleAction":
        return cls(kind="no_op")

    @classmethod
    def play_card(cls, hand_slot: int, x: int, y: int) -> "BattleAction":
        return cls(kind="play_card", hand_slot=hand_slot, placement=PlacementTile(x=x, y=y))

    @classmethod
    def activate_hero(cls, entity_id: int = -1) -> "BattleAction":
        return cls(kind="activate_hero", entity_id=entity_id)


def parse_action(value: Any) -> BattleAction:
    if value is None:
        return BattleAction.noop()
    if isinstance(value, BattleAction):
        return value
    if isinstance(value, Mapping):
        kind = str(value.get("kind", "play_card"))
        if kind == "no_op":
            return BattleAction.noop()
        if kind == "activate_hero":
            return BattleAction.activate_hero(entity_id=int(value.get("entity_id", -1)))
        placement = value.get("placement")
        if isinstance(placement, Mapping):
            x = int(placement.get("x", 0))
            y = int(placement.get("y", 0))
        else:
            x = int(value.get("x", 0))
            y = int(value.get("y", 0))
        return BattleAction.play_card(hand_slot=int(value.get("hand_slot", -1)), x=x, y=y)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return BattleAction.noop()
        if len(value) == 1:
            slot = int(value[0])
            return BattleAction.noop() if slot < 0 else BattleAction.play_card(slot, 0, 0)
        if len(value) == 2:
            slot, third = int(value[0]), int(value[1])
            if slot < 0:
                return BattleAction.activate_hero(entity_id=third)
            return BattleAction.play_card(slot, 0, third)
        return BattleAction.play_card(int(value[0]), int(value[1]), int(value[2]))
    if isinstance(value, int):
        return BattleAction.noop() if value < 0 else BattleAction.play_card(value, 0, 0)
    raise TypeError(f"Unsupported action value: {type(value)!r}")
