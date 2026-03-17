from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict


@dataclass
class Entity:
    entity_id: int
    kind: str
    team: int
    lane: int
    x: float
    y: float
    radius: float
    hp: float
    max_hp: float
    is_flying: bool = False
    is_building: bool = False
    template_id: str = ""

    @property
    def alive(self) -> bool:
        return self.hp > 0

    def clamp_hp(self) -> None:
        self.hp = max(0.0, min(self.hp, self.max_hp))


@dataclass
class Unit(Entity):
    attack_damage: float = 0.0
    attack_range: float = 0.0
    attack_cooldown: float = 1.0
    attack_timer: float = 0.0
    move_speed: float = 0.0
    target_type: str = "any"
    projectile_speed: float = 0.0
    splash_radius: float = 0.0
    shield_ratio: float = 0.0
    slow_multiplier: float = 1.0
    slow_until: float = 0.0
    stun_until: float = 0.0
    dash_bonus_damage: float = 0.0
    dash_distance: float = 0.0
    anti_air_bonus: float = 0.0
    death_bomb_damage: float = 0.0
    death_bomb_radius: float = 0.0
    taunt_radius: float = 0.0
    heal_per_second: float = 0.0
    heal_pulse: float = 0.0
    heal_interval: float = 0.0
    heal_timer: float = 0.0
    invis_until: float = 0.0

    def can_be_targeted(self, now: float) -> bool:
        return now >= self.invis_until

    def is_stunned(self, now: float) -> bool:
        return now < self.stun_until

    def speed_multiplier(self, now: float) -> float:
        return self.slow_multiplier if now < self.slow_until else 1.0


@dataclass
class Tower(Entity):
    attack_damage: float = 0.0
    attack_range: float = 0.0
    attack_cooldown: float = 1.0
    attack_timer: float = 0.0
    target_type: str = "any"
    projectile_speed: float = 0.0
    splash_radius: float = 0.0


@dataclass
class Base(Tower):
    pass


@dataclass
class Projectile(Entity):
    source_team: int = 0
    target_id: int = -1
    damage: float = 0.0
    speed: float = 0.0
    splash_radius: float = 0.0
    slow_multiplier: float = 1.0
    slow_duration: float = 0.0
    stun_duration: float = 0.0
    remaining_life: float = 3.0


@dataclass
class SpellEffect(Entity):
    cast_time_remaining: float = 0.0
    radius_effect: float = 0.0
    damage: float = 0.0
    slow_multiplier: float = 1.0
    slow_duration: float = 0.0
    stun_duration: float = 0.0
    knockback: float = 0.0
    applied: bool = False


def distance(a: Entity, b: Entity) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def to_debug_dict(entity: Entity) -> Dict[str, float | int | str | bool]:
    return {
        "id": entity.entity_id,
        "kind": entity.kind,
        "team": entity.team,
        "lane": entity.lane,
        "x": entity.x,
        "y": entity.y,
        "hp": entity.hp,
        "max_hp": entity.max_hp,
        "alive": entity.alive,
        "template_id": entity.template_id,
        "is_flying": entity.is_flying,
        "is_building": entity.is_building,
    }
