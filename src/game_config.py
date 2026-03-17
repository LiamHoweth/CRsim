from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Literal, Tuple

TargetType = Literal["troop", "building", "tower", "any"]
Rarity = Literal["common", "rare", "epic", "legendary", "champion"]


@dataclass(frozen=True)
class CardTemplate:
    card_id: str
    display_name: str
    rarity: Rarity
    cost: int
    hp: float
    damage: float
    attack_range: float
    attack_cooldown: float
    move_speed: float
    radius: float
    target: TargetType
    is_flying: bool = False
    is_spell: bool = False
    is_building: bool = False
    projectile_speed: float = 0.0
    splash_radius: float = 0.0
    cast_time: float = 0.0
    spell_radius: float = 0.0
    spell_damage: float = 0.0
    slow_multiplier: float = 1.0
    slow_duration: float = 0.0
    stun_duration: float = 0.0
    shield_ratio: float = 0.0
    dash_bonus_damage: float = 0.0
    dash_distance: float = 0.0
    anti_air_bonus: float = 0.0
    death_bomb_damage: float = 0.0
    death_bomb_radius: float = 0.0
    taunt_radius: float = 0.0
    heal_per_second: float = 0.0
    heal_pulse: float = 0.0
    heal_interval: float = 0.0
    invis_duration: float = 0.0
    spawn_count: int = 1


@dataclass
class GameConfig:
    tick_dt: float = 0.05
    max_match_time_s: float = 180.0
    energy_regen_interval_s: float = 2.0
    max_energy: float = 10.0
    deck_size: int = 8
    hand_size: int = 4
    preview_size: int = 1
    card_level_min: int = 1
    card_level_max: int = 10
    stat_growth_per_level: float = 1.10

    arena_length: float = 30.0
    arena_half_width: float = 12.0
    river_x: float = 15.0
    lane_y: Tuple[float, float] = (8.0, -8.0)
    spawn_margin: float = 1.0

    tower_hp: float = 2200.0
    tower_damage: float = 110.0
    tower_attack_range: float = 7.0
    tower_attack_cooldown: float = 1.1
    tower_radius: float = 1.0

    base_hp: float = 4200.0
    base_damage: float = 140.0
    base_attack_range: float = 8.0
    base_attack_cooldown: float = 1.2
    base_radius: float = 1.4

    tower_x_left: float = 7.0
    tower_x_right: float = 23.0
    base_x_left: float = 2.0
    base_x_right: float = 28.0

    illegal_action_penalty: float = 0.01
    damage_reward_scale: float = 1.0 / 8000.0
    win_reward: float = 1.0
    loss_reward: float = -1.0

    obs_max_units_per_lane: int = 6
    obs_unit_features: int = 7
    x_buckets: int = 7

    upgrade_cards_base: Dict[Rarity, int] = field(
        default_factory=lambda: {
            "common": 2,
            "rare": 2,
            "epic": 2,
            "legendary": 1,
            "champion": 1,
        }
    )
    upgrade_cards_growth: Dict[Rarity, float] = field(
        default_factory=lambda: {
            "common": 2.0,
            "rare": 2.0,
            "epic": 1.9,
            "legendary": 1.75,
            "champion": 1.7,
        }
    )
    upgrade_gold_base: int = 500
    upgrade_gold_growth: float = 1.75
    king_level_cap: int = 20
    king_xp_per_upgrade_base: int = 10
    king_xp_growth: float = 1.25

    card_templates: Dict[str, CardTemplate] = field(default_factory=dict)
    default_deck_ids: Tuple[str, ...] = field(
        default_factory=lambda: (
            "stone_warrior",
            "copper_archer",
            "flame_sprite",
            "iron_golem",
            "glacier_mage",
            "storm_rider",
            "rock_sentinel",
            "crystal_beast",
        )
    )

    def __post_init__(self) -> None:
        if not self.card_templates:
            self.card_templates = _build_default_templates()

    def scale_stat(self, value: float, level: int) -> float:
        level = max(self.card_level_min, min(level, self.card_level_max))
        return round(value * (self.stat_growth_per_level ** (level - 1)), 4)

    def scaled_template(self, card_id: str, level: int = 1) -> CardTemplate:
        template = self.card_templates[card_id]
        if level <= 1:
            return template
        return replace(
            template,
            hp=self.scale_stat(template.hp, level),
            damage=self.scale_stat(template.damage, level),
            spell_damage=self.scale_stat(template.spell_damage, level),
            heal_per_second=self.scale_stat(template.heal_per_second, level),
            heal_pulse=self.scale_stat(template.heal_pulse, level),
            death_bomb_damage=self.scale_stat(template.death_bomb_damage, level),
        )

    def quantize(self, value: float) -> float:
        return round(value, 4)

    def clamp_spawn_x(self, team: int, x_value: float) -> float:
        x_value = max(self.spawn_margin, min(self.arena_length - self.spawn_margin, x_value))
        if team == 0:
            return min(x_value, self.river_x - self.spawn_margin)
        return max(x_value, self.river_x + self.spawn_margin)

    def lane_index_to_y(self, lane: int) -> float:
        return self.lane_y[0] if lane == 0 else self.lane_y[1]

    def x_bucket_to_pos(self, team: int, bucket: int) -> float:
        bucket = max(0, min(self.x_buckets - 1, bucket))
        if team == 0:
            usable = (self.river_x - self.spawn_margin) - self.spawn_margin
            x = self.spawn_margin + usable * (bucket / max(1, self.x_buckets - 1))
        else:
            start = self.river_x + self.spawn_margin
            usable = (self.arena_length - self.spawn_margin) - start
            x = start + usable * (bucket / max(1, self.x_buckets - 1))
        return self.quantize(x)

    def get_upgrade_requirements(self, rarity: Rarity, to_level: int) -> Tuple[int, int]:
        to_level = max(self.card_level_min + 1, min(to_level, self.card_level_max))
        level_index = to_level - 1
        cards = int(
            round(
                self.upgrade_cards_base[rarity]
                * (self.upgrade_cards_growth[rarity] ** (level_index - 1))
            )
        )
        gold = int(round(self.upgrade_gold_base * (self.upgrade_gold_growth ** (level_index - 1))))
        return cards, gold

    def get_king_xp_for_upgrade(self, to_level: int) -> int:
        to_level = max(self.card_level_min + 1, min(to_level, self.card_level_max))
        return int(
            round(self.king_xp_per_upgrade_base * (self.king_xp_growth ** (to_level - 2)))
        )

    def validate_default_deck(self) -> None:
        if len(self.default_deck_ids) != self.deck_size:
            raise ValueError("default_deck_ids must match deck_size")
        missing = [card_id for card_id in self.default_deck_ids if card_id not in self.card_templates]
        if missing:
            raise ValueError(f"Unknown card ids in default deck: {missing}")

    def all_card_ids(self) -> List[str]:
        return list(self.card_templates.keys())


def _build_default_templates() -> Dict[str, CardTemplate]:
    templates = {
        "stone_warrior": CardTemplate(
            card_id="stone_warrior",
            display_name="Stone Warrior",
            rarity="common",
            cost=2,
            hp=360,
            damage=45,
            attack_range=0.75,
            attack_cooldown=1.0,
            move_speed=60,
            radius=0.6,
            target="troop",
            shield_ratio=0.30,
        ),
        "copper_archer": CardTemplate(
            card_id="copper_archer",
            display_name="Copper Archer",
            rarity="common",
            cost=3,
            hp=280,
            damage=60,
            attack_range=4.5,
            attack_cooldown=0.9,
            move_speed=60,
            radius=0.5,
            target="any",
            projectile_speed=30.0,
        ),
        "flame_sprite": CardTemplate(
            card_id="flame_sprite",
            display_name="Flame Sprite",
            rarity="rare",
            cost=3,
            hp=1,
            damage=0,
            attack_range=0,
            attack_cooldown=0,
            move_speed=0,
            radius=0.0,
            target="any",
            is_spell=True,
            cast_time=0.3,
            spell_radius=3.0,
            spell_damage=150,
        ),
        "iron_golem": CardTemplate(
            card_id="iron_golem",
            display_name="Iron Golem",
            rarity="epic",
            cost=8,
            hp=4200,
            damage=130,
            attack_range=1.0,
            attack_cooldown=2.5,
            move_speed=30,
            radius=1.2,
            target="building",
            death_bomb_damage=200,
            death_bomb_radius=2.0,
        ),
        "glacier_mage": CardTemplate(
            card_id="glacier_mage",
            display_name="Glacier Mage",
            rarity="rare",
            cost=4,
            hp=500,
            damage=20,
            attack_range=6.0,
            attack_cooldown=0.8,
            move_speed=60,
            radius=0.5,
            target="any",
            projectile_speed=28.0,
            slow_multiplier=0.5,
            slow_duration=2.0,
        ),
        "storm_rider": CardTemplate(
            card_id="storm_rider",
            display_name="Storm Rider",
            rarity="epic",
            cost=4,
            hp=800,
            damage=200,
            attack_range=0.75,
            attack_cooldown=1.2,
            move_speed=90,
            radius=0.5,
            target="any",
            dash_bonus_damage=1.0,
            dash_distance=1.0,
        ),
        "sky_drake": CardTemplate(
            card_id="sky_drake",
            display_name="Sky Drake",
            rarity="rare",
            cost=4,
            hp=900,
            damage=80,
            attack_range=3.5,
            attack_cooldown=1.0,
            move_speed=60,
            radius=0.6,
            target="any",
            is_flying=True,
            projectile_speed=26.0,
            anti_air_bonus=0.5,
        ),
        "rock_sentinel": CardTemplate(
            card_id="rock_sentinel",
            display_name="Rock Sentinel",
            rarity="common",
            cost=3,
            hp=1500,
            damage=90,
            attack_range=5.5,
            attack_cooldown=1.5,
            move_speed=0,
            radius=0.8,
            target="troop",
            is_building=True,
            projectile_speed=30.0,
            taunt_radius=4.0,
        ),
        "healing_totem": CardTemplate(
            card_id="healing_totem",
            display_name="Healing Totem",
            rarity="rare",
            cost=3,
            hp=800,
            damage=0,
            attack_range=0,
            attack_cooldown=0,
            move_speed=0,
            radius=1.0,
            target="troop",
            is_building=True,
            heal_per_second=30,
        ),
        "crystal_beast": CardTemplate(
            card_id="crystal_beast",
            display_name="Crystal Beast",
            rarity="common",
            cost=3,
            hp=50,
            damage=15,
            attack_range=1.0,
            attack_cooldown=0.8,
            move_speed=60,
            radius=0.3,
            target="troop",
            spawn_count=6,
        ),
        "shade_of_night": CardTemplate(
            card_id="shade_of_night",
            display_name="Shade of Night",
            rarity="legendary",
            cost=3,
            hp=600,
            damage=160,
            attack_range=1.0,
            attack_cooldown=1.0,
            move_speed=90,
            radius=0.5,
            target="troop",
            invis_duration=1.0,
        ),
        "arcane_bomber": CardTemplate(
            card_id="arcane_bomber",
            display_name="Arcane Bomber",
            rarity="epic",
            cost=5,
            hp=800,
            damage=220,
            attack_range=3.0,
            attack_cooldown=2.5,
            move_speed=30,
            radius=0.7,
            target="building",
            projectile_speed=20.0,
            splash_radius=2.0,
        ),
        "nature_guardian": CardTemplate(
            card_id="nature_guardian",
            display_name="Nature Guardian",
            rarity="legendary",
            cost=5,
            hp=1000,
            damage=50,
            attack_range=0.5,
            attack_cooldown=1.5,
            move_speed=30,
            radius=0.7,
            target="troop",
            heal_pulse=100,
            heal_interval=10.0,
        ),
    }
    return templates
