from __future__ import annotations

import random
from typing import Optional

from .actions import PlayCardAction


class RandomAgent:
    def __init__(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(seed)

    def act(self, engine: "GameEngine", player_id: int) -> PlayCardAction:
        legal_actions = engine.get_legal_actions(player_id)
        return self.rng.choice(legal_actions)


class HeuristicAgent:
    def __init__(self) -> None:
        self._fallback = RandomAgent(seed=1337)

    def act(self, engine: "GameEngine", player_id: int) -> PlayCardAction:
        legal = engine.get_legal_actions(player_id)
        if len(legal) <= 1:
            return PlayCardAction.noop()

        enemy_id = 1 - player_id
        enemy_lane_pressure = {0: 0.0, 1: 0.0}
        for entity in engine.state.entities.values():
            if entity.team != enemy_id or not entity.alive:
                continue
            if entity.lane in (0, 1):
                river_dist = abs(entity.x - engine.config.river_x)
                enemy_lane_pressure[entity.lane] += 1.0 / max(0.1, river_dist)

        target_lane = 0 if enemy_lane_pressure[0] >= enemy_lane_pressure[1] else 1

        candidates = [action for action in legal if not action.is_noop and action.lane == target_lane]
        if not candidates:
            candidates = [action for action in legal if not action.is_noop]
        if not candidates:
            return PlayCardAction.noop()

        def score(action: PlayCardAction) -> float:
            card = engine.state.players[player_id].hand.cards[action.card_index]
            template = engine.config.scaled_template(card.card_id, card.level)
            pressure_bonus = enemy_lane_pressure.get(action.lane, 0.0)
            if template.target == "building":
                pressure_bonus += 0.2
            if template.is_spell:
                pressure_bonus += 0.1
            return template.cost + pressure_bonus

        return max(candidates, key=score)


# Deferred import for type checking to avoid runtime cycle.
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .engine import GameEngine
