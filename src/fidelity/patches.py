from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Literal, Tuple

from .fixedpoint import SCALE, from_fp, to_fp

Provenance = Literal["official", "measured", "community_seed"]
CardKind = Literal["troop", "building", "spell", "champion", "hero", "tower_troop"]
MovementKind = Literal["ground", "air", "static"]
TargetMode = Literal["ground", "air", "both", "buildings", "towers"]
TargetPriority = Literal["nearest", "buildings", "towers", "support"]


@dataclass(frozen=True)
class ArenaGeometry:
    width_tiles: int = 18
    height_tiles: int = 32
    river_rows: Tuple[int, int] = (15, 16)
    bridge_columns: Tuple[int, int] = (5, 12)
    top_princess_row: int = 4
    bottom_princess_row: int = 27
    top_king_row: int = 1
    bottom_king_row: int = 30
    left_princess_column: int = 5
    right_princess_column: int = 12
    king_column: int = 8

    def in_bounds(self, x_tile: int, y_tile: int) -> bool:
        return 0 <= x_tile < self.width_tiles and 0 <= y_tile < self.height_tiles

    def is_river(self, x_tile: int, y_tile: int) -> bool:
        return self.river_rows[0] <= y_tile <= self.river_rows[1] and x_tile not in self.bridge_columns

    def deployment_rows(self, player: int) -> range:
        if player == 0:
            return range(self.river_rows[1] + 1, self.height_tiles)
        return range(0, self.river_rows[0])

    def tile_to_world(self, x_tile: int, y_tile: int) -> tuple[int, int]:
        return x_tile * SCALE + SCALE // 2, y_tile * SCALE + SCALE // 2


@dataclass(frozen=True)
class SpecialSlotRules:
    evolution_slots: int = 0
    hero_slots: int = 0
    wild_slots: int = 0


@dataclass(frozen=True)
class ElixirPhase:
    start_ms: int
    multiplier_num: int
    multiplier_den: int = 1


@dataclass(frozen=True)
class ResolvedCardStats:
    card_id: str
    level: int
    kind: CardKind
    cost: int
    max_hp: int
    damage: int
    attack_range: int
    sight_range: int
    move_speed: int
    hit_speed_ms: int
    first_hit_ms: int
    deploy_time_ms: int
    collision_radius: int
    projectile_speed: int
    splash_radius: int
    spell_radius: int
    duration_ms: int
    building_lifetime_ms: int
    tower_damage_percent: int
    spawn_count: int
    spawn_spread: int
    target_mode: TargetMode
    target_priority: TargetPriority
    movement_kind: MovementKind
    abilities: Tuple[str, ...]


@dataclass(frozen=True)
class CardBlueprint:
    card_id: str
    display_name: str
    kind: CardKind
    rarity: str
    cost: int
    unlock_arena: int
    reference_level: int = 11
    max_level: int = 16
    can_evolve: bool = False
    movement_kind: MovementKind = "ground"
    target_mode: TargetMode = "both"
    target_priority: TargetPriority = "nearest"
    max_hp: int = 0
    damage: int = 0
    attack_range: int = 0
    sight_range: int = 0
    move_speed: int = 0
    hit_speed_ms: int = 1000
    first_hit_ms: int = 500
    deploy_time_ms: int = 1000
    collision_radius: int = 0
    projectile_speed: int = 0
    splash_radius: int = 0
    spell_radius: int = 0
    duration_ms: int = 0
    building_lifetime_ms: int = 0
    tower_damage_percent: int = 100
    spawn_count: int = 1
    spawn_spread: int = 0
    abilities: Tuple[str, ...] = ()
    provenance: Dict[str, Provenance] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    def resolve(self, level: int, *, level_cap: int | None = None) -> ResolvedCardStats:
        effective_level = min(level, level_cap) if level_cap is not None else level
        effective_level = max(1, min(effective_level, self.max_level))
        hp = _scale_from_reference(self.max_hp, effective_level, self.reference_level)
        damage = _scale_from_reference(self.damage, effective_level, self.reference_level)
        return ResolvedCardStats(
            card_id=self.card_id,
            level=effective_level,
            kind=self.kind,
            cost=self.cost,
            max_hp=hp,
            damage=damage,
            attack_range=self.attack_range,
            sight_range=self.sight_range,
            move_speed=self.move_speed,
            hit_speed_ms=self.hit_speed_ms,
            first_hit_ms=self.first_hit_ms,
            deploy_time_ms=self.deploy_time_ms,
            collision_radius=self.collision_radius,
            projectile_speed=self.projectile_speed,
            splash_radius=self.splash_radius,
            spell_radius=self.spell_radius,
            duration_ms=self.duration_ms,
            building_lifetime_ms=self.building_lifetime_ms,
            tower_damage_percent=self.tower_damage_percent,
            spawn_count=self.spawn_count,
            spawn_spread=self.spawn_spread,
            target_mode=self.target_mode,
            target_priority=self.target_priority,
            movement_kind=self.movement_kind,
            abilities=self.abilities,
        )


@dataclass(frozen=True)
class ModeRules:
    mode_id: str
    display_name: str
    card_level_cap: int | None
    tower_level_cap: int | None
    requires_owned_cards: bool = True
    max_match_ms: int = 180_000
    overtime_ms: int = 120_000
    tiebreaker: str = "crown_tower_hp"
    elixir_generation_ms: int = 2_800
    elixir_phases: Tuple[ElixirPhase, ...] = (
        ElixirPhase(start_ms=0, multiplier_num=1),
        ElixirPhase(start_ms=120_000, multiplier_num=2),
        ElixirPhase(start_ms=180_000, multiplier_num=2),
        ElixirPhase(start_ms=240_000, multiplier_num=3),
    )
    special_slots: SpecialSlotRules = field(default_factory=SpecialSlotRules)


@dataclass(frozen=True)
class PatchData:
    patch_id: str
    released_on: str
    title: str
    geometry: ArenaGeometry
    modes: Dict[str, ModeRules]
    cards: Dict[str, CardBlueprint]
    default_deck: Tuple[str, ...]
    default_tower_troop: str
    crown_tower_hp: int
    king_tower_hp: int
    crown_tower_range: int
    king_tower_range: int
    crown_tower_collision_radius: int
    king_tower_collision_radius: int
    official_sources: Tuple[str, ...] = ()
    research_sources: Tuple[str, ...] = ()

    def card(self, card_id: str) -> CardBlueprint:
        return self.cards[card_id]

    def mode(self, mode_id: str) -> ModeRules:
        return self.modes[mode_id]

    def card_ids_by_kind(self, kind: CardKind) -> Tuple[str, ...]:
        return tuple(card.card_id for card in self.cards.values() if card.kind == kind)


def _scale_from_reference(base_value: int, level: int, reference_level: int) -> int:
    if base_value <= 0 or level == reference_level:
        return base_value
    delta = level - reference_level
    factor = 1.1 ** delta
    return int(round(base_value * factor))


def list_patches() -> Tuple[str, ...]:
    return tuple(sorted(_PATCHES))


def load_patch(patch_id: str = "live_2026_03_17") -> PatchData:
    try:
        return _PATCHES[patch_id]
    except KeyError as exc:
        raise ValueError(f"Unknown patch id: {patch_id}") from exc


def _tower_troop(
    *,
    card_id: str,
    name: str,
    damage: int,
    hit_speed_ms: int,
    attack_range_tiles: float,
    abilities: Iterable[str] = (),
    notes: Iterable[str] = (),
) -> CardBlueprint:
    return CardBlueprint(
        card_id=card_id,
        display_name=name,
        kind="tower_troop",
        rarity="tower",
        cost=0,
        unlock_arena=1,
        reference_level=11,
        max_level=16,
        movement_kind="static",
        target_mode="both",
        target_priority="nearest",
        damage=damage,
        attack_range=to_fp(attack_range_tiles),
        sight_range=to_fp(attack_range_tiles),
        hit_speed_ms=hit_speed_ms,
        first_hit_ms=250,
        collision_radius=to_fp(0.9),
        projectile_speed=to_fp(18.0),
        abilities=tuple(abilities),
        provenance={"damage": "community_seed", "hit_speed_ms": "community_seed"},
        notes=tuple(notes),
    )


def _card(
    *,
    card_id: str,
    display_name: str,
    kind: CardKind,
    rarity: str,
    cost: int,
    unlock_arena: int,
    max_hp: int = 0,
    damage: int = 0,
    attack_range_tiles: float = 0.0,
    sight_range_tiles: float = 0.0,
    move_speed_tiles_per_s: float = 0.0,
    hit_speed_ms: int = 1000,
    first_hit_ms: int = 500,
    deploy_time_ms: int = 1000,
    collision_radius_tiles: float = 0.35,
    projectile_speed_tiles_per_s: float = 0.0,
    splash_radius_tiles: float = 0.0,
    spell_radius_tiles: float = 0.0,
    duration_ms: int = 0,
    building_lifetime_ms: int = 0,
    tower_damage_percent: int = 100,
    spawn_count: int = 1,
    spawn_spread_tiles: float = 0.35,
    can_evolve: bool = False,
    movement_kind: MovementKind = "ground",
    target_mode: TargetMode = "both",
    target_priority: TargetPriority = "nearest",
    abilities: Iterable[str] = (),
    notes: Iterable[str] = (),
) -> CardBlueprint:
    provenance = {
        "max_hp": "community_seed",
        "damage": "community_seed",
        "attack_range": "community_seed",
        "sight_range": "community_seed",
        "move_speed": "community_seed",
        "hit_speed_ms": "community_seed",
    }
    if kind == "spell":
        provenance["tower_damage_percent"] = "community_seed"
    return CardBlueprint(
        card_id=card_id,
        display_name=display_name,
        kind=kind,
        rarity=rarity,
        cost=cost,
        unlock_arena=unlock_arena,
        can_evolve=can_evolve,
        movement_kind=movement_kind,
        target_mode=target_mode,
        target_priority=target_priority,
        max_hp=max_hp,
        damage=damage,
        attack_range=to_fp(attack_range_tiles),
        sight_range=to_fp(sight_range_tiles),
        move_speed=to_fp(move_speed_tiles_per_s),
        hit_speed_ms=hit_speed_ms,
        first_hit_ms=first_hit_ms,
        deploy_time_ms=deploy_time_ms,
        collision_radius=to_fp(collision_radius_tiles),
        projectile_speed=to_fp(projectile_speed_tiles_per_s),
        splash_radius=to_fp(splash_radius_tiles),
        spell_radius=to_fp(spell_radius_tiles),
        duration_ms=duration_ms,
        building_lifetime_ms=building_lifetime_ms,
        tower_damage_percent=tower_damage_percent,
        spawn_count=spawn_count,
        spawn_spread=to_fp(spawn_spread_tiles),
        abilities=tuple(abilities),
        provenance=provenance,
        notes=tuple(notes),
    )


def _build_live_2026_03_17() -> PatchData:
    geometry = ArenaGeometry()
    cards = {
        "princess_tower": _tower_troop(
            card_id="princess_tower",
            name="Princess Tower",
            damage=159,
            hit_speed_ms=1000,
            attack_range_tiles=7.5,
            notes=("Baseline tower troop available to all players.",),
        ),
        "royal_chef": _tower_troop(
            card_id="royal_chef",
            name="Royal Chef",
            damage=133,
            hit_speed_ms=1100,
            attack_range_tiles=7.5,
            abilities=("support_buff",),
            notes=(
                "Passive support behavior is not yet modeled.",
                "Attack cadence is seeded from community data until emulator traces replace it.",
            ),
        ),
        "knight": _card(
            card_id="knight",
            display_name="Knight",
            kind="troop",
            rarity="common",
            cost=3,
            unlock_arena=1,
            max_hp=2092,
            damage=202,
            attack_range_tiles=1.2,
            sight_range_tiles=5.5,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=1200,
            first_hit_ms=400,
            collision_radius_tiles=0.55,
        ),
        "archers": _card(
            card_id="archers",
            display_name="Archers",
            kind="troop",
            rarity="common",
            cost=3,
            unlock_arena=1,
            max_hp=321,
            damage=126,
            attack_range_tiles=5.0,
            sight_range_tiles=6.0,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=900,
            first_hit_ms=300,
            collision_radius_tiles=0.4,
            projectile_speed_tiles_per_s=18.0,
            spawn_count=2,
            spawn_spread_tiles=0.8,
            can_evolve=True,
        ),
        "giant": _card(
            card_id="giant",
            display_name="Giant",
            kind="troop",
            rarity="rare",
            cost=5,
            unlock_arena=1,
            max_hp=4091,
            damage=318,
            attack_range_tiles=1.2,
            sight_range_tiles=5.5,
            move_speed_tiles_per_s=1.6,
            hit_speed_ms=1500,
            first_hit_ms=500,
            collision_radius_tiles=0.75,
            target_mode="buildings",
            target_priority="buildings",
        ),
        "musketeer": _card(
            card_id="musketeer",
            display_name="Musketeer",
            kind="troop",
            rarity="rare",
            cost=4,
            unlock_arena=1,
            max_hp=720,
            damage=239,
            attack_range_tiles=6.0,
            sight_range_tiles=7.0,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=1100,
            first_hit_ms=400,
            collision_radius_tiles=0.45,
            projectile_speed_tiles_per_s=19.0,
        ),
        "skeletons": _card(
            card_id="skeletons",
            display_name="Skeletons",
            kind="troop",
            rarity="common",
            cost=1,
            unlock_arena=1,
            max_hp=110,
            damage=81,
            attack_range_tiles=0.8,
            sight_range_tiles=5.5,
            move_speed_tiles_per_s=2.4,
            hit_speed_ms=1000,
            first_hit_ms=200,
            collision_radius_tiles=0.28,
            spawn_count=3,
            spawn_spread_tiles=0.9,
            can_evolve=True,
        ),
        "cannon": _card(
            card_id="cannon",
            display_name="Cannon",
            kind="building",
            rarity="common",
            cost=3,
            unlock_arena=3,
            max_hp=1421,
            damage=212,
            attack_range_tiles=5.5,
            sight_range_tiles=6.0,
            hit_speed_ms=900,
            first_hit_ms=200,
            collision_radius_tiles=0.7,
            projectile_speed_tiles_per_s=18.0,
            movement_kind="static",
            building_lifetime_ms=30_000,
            target_mode="ground",
        ),
        "fireball": _card(
            card_id="fireball",
            display_name="Fireball",
            kind="spell",
            rarity="rare",
            cost=4,
            unlock_arena=1,
            damage=689,
            spell_radius_tiles=2.5,
            deploy_time_ms=1000,
            tower_damage_percent=75,
            abilities=("direct_damage", "splash"),
        ),
        "arrows": _card(
            card_id="arrows",
            display_name="Arrows",
            kind="spell",
            rarity="common",
            cost=3,
            unlock_arena=1,
            damage=377,
            spell_radius_tiles=3.5,
            deploy_time_ms=1200,
            tower_damage_percent=70,
            abilities=("direct_damage", "splash"),
        ),
        "hog_rider": _card(
            card_id="hog_rider",
            display_name="Hog Rider",
            kind="troop",
            rarity="rare",
            cost=4,
            unlock_arena=5,
            max_hp=1696,
            damage=396,
            attack_range_tiles=1.0,
            sight_range_tiles=5.5,
            move_speed_tiles_per_s=2.8,
            hit_speed_ms=1600,
            first_hit_ms=400,
            collision_radius_tiles=0.55,
            target_mode="buildings",
            target_priority="buildings",
        ),
        "firecracker": _card(
            card_id="firecracker",
            display_name="Firecracker",
            kind="troop",
            rarity="common",
            cost=3,
            unlock_arena=12,
            max_hp=304,
            damage=158,
            attack_range_tiles=5.5,
            sight_range_tiles=6.5,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=1800,
            first_hit_ms=450,
            collision_radius_tiles=0.4,
            projectile_speed_tiles_per_s=19.0,
            splash_radius_tiles=1.5,
            can_evolve=True,
        ),
        "tornado": _card(
            card_id="tornado",
            display_name="Tornado",
            kind="spell",
            rarity="epic",
            cost=3,
            unlock_arena=15,
            damage=84,
            spell_radius_tiles=3.5,
            deploy_time_ms=300,
            duration_ms=1000,
            tower_damage_percent=0,
            abilities=("pull", "tick_damage", "king_activation_seed"),
        ),
        "little_prince": _card(
            card_id="little_prince",
            display_name="Little Prince",
            kind="champion",
            rarity="champion",
            cost=3,
            unlock_arena=17,
            max_hp=520,
            damage=132,
            attack_range_tiles=5.5,
            sight_range_tiles=6.5,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=900,
            first_hit_ms=350,
            collision_radius_tiles=0.42,
            projectile_speed_tiles_per_s=19.0,
            abilities=("active_ability",),
            notes=("Champion ability framework is present; Little Prince ability logic is not yet implemented.",),
        ),
        "hero_barbarian_barrel": _card(
            card_id="hero_barbarian_barrel",
            display_name="Hero Barbarian Barrel",
            kind="hero",
            rarity="hero",
            cost=3,
            unlock_arena=5,
            max_hp=1300,
            damage=195,
            attack_range_tiles=1.0,
            sight_range_tiles=5.5,
            move_speed_tiles_per_s=2.2,
            hit_speed_ms=1200,
            first_hit_ms=350,
            collision_radius_tiles=0.5,
            abilities=("rowdy_reroll",),
            notes=("Hero active ability is represented in the API but not yet simulated.",),
        ),
        "hero_magic_archer": _card(
            card_id="hero_magic_archer",
            display_name="Hero Magic Archer",
            kind="hero",
            rarity="hero",
            cost=4,
            unlock_arena=5,
            max_hp=500,
            damage=160,
            attack_range_tiles=7.0,
            sight_range_tiles=7.5,
            move_speed_tiles_per_s=2.0,
            hit_speed_ms=1100,
            first_hit_ms=350,
            collision_radius_tiles=0.42,
            projectile_speed_tiles_per_s=22.0,
            abilities=("triple_threat",),
            notes=("Hero active ability is represented in the API but not yet simulated.",),
        ),
    }
    slot_rules = SpecialSlotRules(evolution_slots=1, hero_slots=1, wild_slots=1)
    modes = {
        "trophy_road": ModeRules(
            mode_id="trophy_road",
            display_name="Trophy Road 1v1",
            card_level_cap=None,
            tower_level_cap=None,
            special_slots=slot_rules,
        ),
        "ranked": ModeRules(
            mode_id="ranked",
            display_name="Ranked 1v1",
            card_level_cap=15,
            tower_level_cap=15,
            special_slots=slot_rules,
        ),
        "challenge": ModeRules(
            mode_id="challenge",
            display_name="Challenges 1v1",
            card_level_cap=11,
            tower_level_cap=11,
            special_slots=slot_rules,
        ),
        "friendly_battle": ModeRules(
            mode_id="friendly_battle",
            display_name="Friendly Battle",
            card_level_cap=11,
            tower_level_cap=11,
            special_slots=slot_rules,
        ),
        "global_tournament": ModeRules(
            mode_id="global_tournament",
            display_name="Global Tournament",
            card_level_cap=11,
            tower_level_cap=11,
            special_slots=slot_rules,
        ),
    }
    return PatchData(
        patch_id="live_2026_03_17",
        released_on="2026-03-17",
        title="Live March 2026 standard 1v1 ruleset",
        geometry=geometry,
        modes=modes,
        cards=cards,
        default_deck=(
            "knight",
            "archers",
            "giant",
            "musketeer",
            "skeletons",
            "cannon",
            "fireball",
            "arrows",
        ),
        default_tower_troop="princess_tower",
        crown_tower_hp=3052,
        king_tower_hp=4824,
        crown_tower_range=to_fp(7.5),
        king_tower_range=to_fp(7.5),
        crown_tower_collision_radius=to_fp(0.9),
        king_tower_collision_radius=to_fp(1.15),
        official_sources=(
            "https://supercell.com/en/games/clashroyale/blog/release-notes/game-update-new-tower-troop-royal-chef/",
            "https://supercell.com/en/games/clashroyale/blog/release-notes/december-update-2025/",
            "https://supercell.com/en/games/clashroyale/blog/release-notes/march-update-2026/",
            "https://supercell.com/en/games/clashroyale/blog/release-notes/november-update/",
        ),
        research_sources=(
            "https://royaleapi.com/blog/secret-stats",
            "https://ddocs.royaleapi.com/strategy/tornado.html",
            "https://ddocs.royaleapi.com/strategy/tornado2.html",
        ),
    )


_PATCHES: Dict[str, PatchData] = {
    "live_2026_03_17": _build_live_2026_03_17(),
}


__all__ = [
    "ArenaGeometry",
    "CardBlueprint",
    "CardKind",
    "ElixirPhase",
    "ModeRules",
    "PatchData",
    "Provenance",
    "ResolvedCardStats",
    "SpecialSlotRules",
    "from_fp",
    "list_patches",
    "load_patch",
]
