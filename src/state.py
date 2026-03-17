from __future__ import annotations

import base64
import copy
from dataclasses import dataclass, field
import pickle
import random
from typing import Any, Dict, List, Optional

from .cards import Card, Deck, Hand
from .entities import Base, Entity, Tower
from .game_config import GameConfig


@dataclass
class PlayerProgression:
    gold: int = 0
    king_level: int = 1
    king_xp: int = 0
    card_counts: Dict[str, int] = field(default_factory=dict)
    card_levels: Dict[str, int] = field(default_factory=dict)

    def get_level(self, card_id: str) -> int:
        return self.card_levels.get(card_id, 1)


@dataclass
class PlayerState:
    player_id: int
    energy: float
    energy_regen_timer: float
    deck: Deck
    hand: Hand
    tower_ids: List[int] = field(default_factory=list)
    base_id: int = -1
    illegal_actions: int = 0
    progression: PlayerProgression = field(default_factory=PlayerProgression)
    step_damage_dealt: float = 0.0
    step_damage_taken: float = 0.0

    def reset_step_counters(self) -> None:
        self.step_damage_dealt = 0.0
        self.step_damage_taken = 0.0

    def hand_card_levels(self) -> Dict[str, int]:
        return {card.card_id: card.level for card in self.hand.cards}


@dataclass
class GameState:
    config: GameConfig
    seed: int
    rng: random.Random
    time_s: float = 0.0
    step_count: int = 0
    done: bool = False
    winner: Optional[int] = None
    next_entity_id: int = 1
    entities: Dict[int, Entity] = field(default_factory=dict)
    players: Dict[int, PlayerState] = field(default_factory=dict)
    action_log: List[Dict[str, Any]] = field(default_factory=list)

    @classmethod
    def new_match(cls, config: GameConfig, seed: int) -> "GameState":
        config.validate_default_deck()
        rng = random.Random(seed)
        state = cls(config=config, seed=seed, rng=rng)
        state.players[0] = _build_player_state(config, player_id=0, rng=rng)
        state.players[1] = _build_player_state(config, player_id=1, rng=rng)
        state._spawn_initial_structures()
        return state

    def clone(self) -> "GameState":
        return copy.deepcopy(self)

    def reserve_entity_id(self) -> int:
        entity_id = self.next_entity_id
        self.next_entity_id += 1
        return entity_id

    def add_entity(self, entity: Entity) -> None:
        self.entities[entity.entity_id] = entity

    def remove_entity(self, entity_id: int) -> None:
        self.entities.pop(entity_id, None)

    def living_entities(self) -> List[Entity]:
        return [entity for entity in self.entities.values() if entity.alive]

    def enemy_player(self, player_id: int) -> int:
        return 1 - player_id

    def _spawn_initial_structures(self) -> None:
        for player_id in (0, 1):
            if player_id == 0:
                tower_x = self.config.tower_x_left
                base_x = self.config.base_x_left
            else:
                tower_x = self.config.tower_x_right
                base_x = self.config.base_x_right

            towers = []
            for lane_idx, lane_y in enumerate(self.config.lane_y):
                tower = Tower(
                    entity_id=self.reserve_entity_id(),
                    kind="tower",
                    team=player_id,
                    lane=lane_idx,
                    x=tower_x,
                    y=lane_y,
                    radius=self.config.tower_radius,
                    hp=self.config.tower_hp,
                    max_hp=self.config.tower_hp,
                    is_building=True,
                    template_id="lane_tower",
                    attack_damage=self.config.tower_damage,
                    attack_range=self.config.tower_attack_range,
                    attack_cooldown=self.config.tower_attack_cooldown,
                    target_type="any",
                    projectile_speed=35.0,
                )
                self.add_entity(tower)
                towers.append(tower.entity_id)

            base = Base(
                entity_id=self.reserve_entity_id(),
                kind="base",
                team=player_id,
                lane=-1,
                x=base_x,
                y=0.0,
                radius=self.config.base_radius,
                hp=self.config.base_hp,
                max_hp=self.config.base_hp,
                is_building=True,
                template_id="base",
                attack_damage=self.config.base_damage,
                attack_range=self.config.base_attack_range,
                attack_cooldown=self.config.base_attack_cooldown,
                target_type="any",
                projectile_speed=35.0,
            )
            self.add_entity(base)

            player = self.players[player_id]
            player.tower_ids = towers
            player.base_id = base.entity_id

    def to_dict(self) -> Dict[str, Any]:
        rng_blob = base64.b64encode(pickle.dumps(self.rng.getstate())).decode("ascii")
        return {
            "seed": self.seed,
            "time_s": self.time_s,
            "step_count": self.step_count,
            "done": self.done,
            "winner": self.winner,
            "rng_state_b64": rng_blob,
            "next_entity_id": self.next_entity_id,
            "action_log": copy.deepcopy(self.action_log),
            "players": {
                pid: {
                    "energy": p.energy,
                    "energy_regen_timer": p.energy_regen_timer,
                    "illegal_actions": p.illegal_actions,
                    "tower_ids": list(p.tower_ids),
                    "base_id": p.base_id,
                    "hand": [{"card_id": c.card_id, "level": c.level} for c in p.hand.cards],
                    "preview": [{"card_id": c.card_id, "level": c.level} for c in p.hand.preview],
                    "deck_queue": [
                        {"card_id": c.card_id, "level": c.level} for c in p.hand.deck.as_list()
                    ],
                    "progression": {
                        "gold": p.progression.gold,
                        "king_level": p.progression.king_level,
                        "king_xp": p.progression.king_xp,
                        "card_counts": dict(p.progression.card_counts),
                        "card_levels": dict(p.progression.card_levels),
                    },
                }
                for pid, p in self.players.items()
            },
            "entities": {
                entity_id: {
                    key: value
                    for key, value in entity.__dict__.items()
                    if isinstance(value, (int, float, str, bool))
                }
                for entity_id, entity in self.entities.items()
            },
        }


def _build_player_state(config: GameConfig, player_id: int, rng: random.Random) -> PlayerState:
    cards = [Card(card_id=card_id, level=1) for card_id in config.default_deck_ids]
    deck = Deck(cards=cards, rng=rng, shuffle_on_init=True)
    hand = Hand(deck=deck, size=config.hand_size, preview_size=config.preview_size)
    progression = PlayerProgression(
        gold=5000,
        king_level=1,
        king_xp=0,
        card_counts={card_id: 0 for card_id in config.all_card_ids()},
        card_levels={card_id: 1 for card_id in config.all_card_ids()},
    )
    return PlayerState(
        player_id=player_id,
        energy=config.max_energy / 2.0,
        energy_regen_timer=0.0,
        deck=deck,
        hand=hand,
        progression=progression,
    )
