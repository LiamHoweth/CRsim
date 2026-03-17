from __future__ import annotations

import copy
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from .actions import BattleAction, PlacementTile, parse_action
from .fixedpoint import ELIXIR_SCALE, SCALE, clamp, distance, overlaps, separate_points, step_toward
from .patches import PatchData, ResolvedCardStats, load_patch
from .progression import AccountState, create_account, validate_deck


@dataclass
class CardCycle:
    hand: List[str]
    queue: List[str]

    @classmethod
    def from_deck(cls, cards: tuple[str, ...], rng: random.Random) -> "CardCycle":
        shuffled = list(cards)
        rng.shuffle(shuffled)
        return cls(hand=shuffled[:4], queue=shuffled[4:])

    def play(self, hand_slot: int) -> str:
        if hand_slot < 0 or hand_slot >= len(self.hand):
            raise IndexError("invalid hand slot")
        played = self.hand[hand_slot]
        replacement = self.queue.pop(0)
        self.hand[hand_slot] = replacement
        self.queue.append(played)
        return played

    def preview(self) -> str | None:
        return self.queue[0] if self.queue else None


@dataclass
class EntityState:
    entity_id: int
    owner: int
    entity_type: str
    card_id: str
    card_kind: str
    team: int
    x: int
    y: int
    radius: int
    hp: int
    max_hp: int
    damage: int
    attack_range: int
    sight_range: int
    move_speed: int
    hit_speed_ms: int
    attack_timer_ms: int
    deploy_timer_ms: int
    projectile_speed: int
    splash_radius: int
    spell_radius: int
    duration_remaining_ms: int
    lifetime_remaining_ms: int
    tower_damage_percent: int
    target_mode: str
    target_priority: str
    movement_kind: str
    abilities: tuple[str, ...]
    activated: bool = True
    king_tower: bool = False
    structure_slot: str = ""
    target_id: int = -1
    target_x: int = 0
    target_y: int = 0
    source_team: int = -1
    source_entity_id: int = -1
    lane_index: int = 0
    spawn_level: int = 11
    first_attack_pending: bool = True
    spell_applied: bool = False

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def is_building(self) -> bool:
        return self.card_kind in {"building", "tower_troop"} or self.structure_slot != ""

    @property
    def is_projectile(self) -> bool:
        return self.entity_type == "projectile"

    @property
    def is_spell(self) -> bool:
        return self.entity_type == "spell"

    @property
    def is_structure(self) -> bool:
        return self.entity_type == "structure"


@dataclass
class PlayerBattleState:
    player_id: int
    account: AccountState
    cycle: CardCycle
    elixir_fp: int
    elixir_remainder_fp: int = 0
    illegal_actions: int = 0
    crown_count: int = 0
    tower_ids: list[int] = field(default_factory=list)
    king_tower_id: int = -1
    step_damage_dealt: int = 0
    step_damage_taken: int = 0

    def reset_step_counters(self) -> None:
        self.step_damage_dealt = 0
        self.step_damage_taken = 0


class BattleMatch:
    def __init__(
        self,
        *,
        patch_id: str = "live_2026_03_17",
        patch: PatchData | None = None,
        mode: str = "ranked",
        left_account: AccountState | None = None,
        right_account: AccountState | None = None,
        seed: int = 0,
        decision_step_ms: int = 100,
        tick_ms: int = 50,
    ) -> None:
        self.patch = patch or load_patch(patch_id)
        self.mode = mode
        self.mode_rules = self.patch.mode(mode)
        self.seed = seed
        self.decision_step_ms = decision_step_ms
        self.tick_ms = tick_ms
        self.rng = random.Random(seed)
        self.accounts = {
            0: left_account or create_account({"player_name": "Left"}, patch=self.patch),
            1: right_account or create_account({"player_name": "Right"}, patch=self.patch),
        }
        for player_id, account in self.accounts.items():
            validation = validate_deck(self.patch, self.mode_rules, account)
            if not validation.ok:
                raise ValueError(
                    f"Invalid deck for player {player_id}: {', '.join(validation.errors)}"
                )
        self._card_id_to_idx = {
            card_id: index for index, card_id in enumerate(sorted(self.patch.cards.keys()))
        }
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.time_ms = 0
        self.done = False
        self.winner: int | None = None
        self.done_reason = ""
        self.next_entity_id = 1
        self.entities: Dict[int, EntityState] = {}
        self.action_log: list[Dict[str, Any]] = []
        self._last_illegal_actions = {0: 0, 1: 0}
        self.players = {
            player_id: PlayerBattleState(
                player_id=player_id,
                account=account,
                cycle=CardCycle.from_deck(account.deck.cards, self.rng),
                elixir_fp=5 * ELIXIR_SCALE,
            )
            for player_id, account in self.accounts.items()
        }
        self._spawn_initial_towers()
        return self.get_observation()

    def clone(self) -> "BattleMatch":
        return copy.deepcopy(self)

    def load_patch(self, patch_id: str) -> None:
        self.patch = load_patch(patch_id)

    def legal_actions(self, player: int) -> list[BattleAction]:
        if self.done:
            return [BattleAction.noop()]
        legal = [BattleAction.noop()]
        player_state = self.players[player]
        account = player_state.account
        for hand_slot, card_id in enumerate(player_state.cycle.hand):
            blueprint = self.patch.card(card_id)
            level = account.effective_level(card_id, self.mode_rules)
            resolved = blueprint.resolve(level, level_cap=self.mode_rules.card_level_cap)
            if player_state.elixir_fp < resolved.cost * ELIXIR_SCALE:
                continue
            for tile in self._legal_placements(player, resolved):
                legal.append(BattleAction.play_card(hand_slot, tile.x, tile.y))
        hero_entity = self._find_hero_entity(player)
        if hero_entity is not None:
            legal.append(BattleAction.activate_hero(hero_entity.entity_id))
        return legal

    def step(
        self,
        action_left: Any = None,
        action_right: Any = None,
        *,
        dt_ms: int | None = None,
    ) -> tuple[Dict[str, Any], Dict[int, float], bool, Dict[str, Any]]:
        if self.done:
            obs = self.get_observation()
            return obs, {0: 0.0, 1: 0.0}, True, {"warning": "match_already_done"}

        dt_ms = self.decision_step_ms if dt_ms is None else max(1, int(dt_ms))
        self._last_illegal_actions = {0: 0, 1: 0}
        for player_state in self.players.values():
            player_state.reset_step_counters()

        parsed = {0: parse_action(action_left), 1: parse_action(action_right)}
        self._apply_action(0, parsed[0])
        self._apply_action(1, parsed[1])

        remaining = dt_ms
        while remaining > 0 and not self.done:
            substep = min(self.tick_ms, remaining)
            self._regen_elixir(substep)
            self._tick_durations(substep)
            self._tick_spells(substep)
            self._tick_projectiles(substep)
            self._tick_units_and_structures(substep)
            self._settle_collisions()
            self._cleanup_dead_entities()
            self.time_ms += substep
            remaining -= substep
            self._check_terminal()

        rewards = self._compute_rewards()
        obs = self.get_observation()
        info = {
            "winner": self.winner,
            "time_ms": self.time_ms,
            "done_reason": self.done_reason,
            "illegal_actions_step": dict(self._last_illegal_actions),
            "action_log_size": len(self.action_log),
        }
        return obs, rewards, self.done, info

    def get_observation(self) -> Dict[str, Any]:
        return {
            "player_0": self._build_player_observation(0),
            "player_1": self._build_player_observation(1),
            "time_remaining_ms": self._remaining_match_ms(),
            "done": self.done,
            "winner": self.winner,
        }

    def serialize_state(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch.patch_id,
            "mode": self.mode,
            "seed": self.seed,
            "time_ms": self.time_ms,
            "done": self.done,
            "winner": self.winner,
            "done_reason": self.done_reason,
            "players": {
                player_id: {
                    "elixir_fp": state.elixir_fp,
                    "hand": list(state.cycle.hand),
                    "queue": list(state.cycle.queue),
                    "tower_ids": list(state.tower_ids),
                    "king_tower_id": state.king_tower_id,
                    "crown_count": state.crown_count,
                    "illegal_actions": state.illegal_actions,
                }
                for player_id, state in self.players.items()
            },
            "entities": {
                entity_id: {
                    key: value
                    for key, value in entity.__dict__.items()
                    if isinstance(value, (int, str, bool, tuple))
                }
                for entity_id, entity in sorted(self.entities.items())
            },
        }

    def serialize_replay(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch.patch_id,
            "mode": self.mode,
            "seed": self.seed,
            "decision_step_ms": self.decision_step_ms,
            "tick_ms": self.tick_ms,
            "actions": copy.deepcopy(self.action_log),
        }

    def render(self, mode: str = "state") -> Any:
        if mode == "state":
            return self.serialize_state()
        if mode == "debug":
            return self._render_debug()
        if mode == "vision":
            return self._render_vision()
        raise ValueError(f"Unsupported render mode: {mode}")

    def _spawn_initial_towers(self) -> None:
        geometry = self.patch.geometry
        for player_id, player_state in self.players.items():
            tower_level = player_state.account.effective_tower_level(self.mode_rules)
            tower_troop = self.patch.card(player_state.account.deck.tower_troop).resolve(
                tower_level, level_cap=self.mode_rules.tower_level_cap
            )
            if player_id == 0:
                princess_row = geometry.bottom_princess_row
                king_row = geometry.bottom_king_row
            else:
                princess_row = geometry.top_princess_row
                king_row = geometry.top_king_row
            for lane_index, column in enumerate(
                (geometry.left_princess_column, geometry.right_princess_column)
            ):
                x, y = geometry.tile_to_world(column, princess_row)
                tower = self._create_structure(
                    owner=player_id,
                    card_id=tower_troop.card_id,
                    x=x,
                    y=y,
                    hp=self._scale_structure_hp(self.patch.crown_tower_hp, tower_level),
                    radius=self.patch.crown_tower_collision_radius,
                    range_fp=self.patch.crown_tower_range,
                    stats=tower_troop,
                    slot=f"princess_{lane_index}",
                    king_tower=False,
                    lane_index=lane_index,
                )
                self.entities[tower.entity_id] = tower
                player_state.tower_ids.append(tower.entity_id)
            x, y = geometry.tile_to_world(geometry.king_column, king_row)
            king = self._create_structure(
                owner=player_id,
                card_id=tower_troop.card_id,
                x=x,
                y=y,
                hp=self._scale_structure_hp(self.patch.king_tower_hp, tower_level),
                radius=self.patch.king_tower_collision_radius,
                range_fp=self.patch.king_tower_range,
                stats=tower_troop,
                slot="king",
                king_tower=True,
                lane_index=0,
            )
            king.activated = False
            self.entities[king.entity_id] = king
            player_state.king_tower_id = king.entity_id

    def _scale_structure_hp(self, base_hp: int, tower_level: int) -> int:
        reference = 11
        if tower_level == reference:
            return base_hp
        return int(round(base_hp * (1.1 ** (tower_level - reference))))

    def _create_structure(
        self,
        *,
        owner: int,
        card_id: str,
        x: int,
        y: int,
        hp: int,
        radius: int,
        range_fp: int,
        stats: ResolvedCardStats,
        slot: str,
        king_tower: bool,
        lane_index: int,
    ) -> EntityState:
        return EntityState(
            entity_id=self._reserve_entity_id(),
            owner=owner,
            entity_type="structure",
            card_id=card_id,
            card_kind="tower_troop",
            team=owner,
            x=x,
            y=y,
            radius=radius,
            hp=hp,
            max_hp=hp,
            damage=stats.damage,
            attack_range=range_fp,
            sight_range=range_fp,
            move_speed=0,
            hit_speed_ms=stats.hit_speed_ms,
            attack_timer_ms=stats.first_hit_ms,
            deploy_timer_ms=0,
            projectile_speed=stats.projectile_speed,
            splash_radius=stats.splash_radius,
            spell_radius=0,
            duration_remaining_ms=0,
            lifetime_remaining_ms=0,
            tower_damage_percent=100,
            target_mode=stats.target_mode,
            target_priority=stats.target_priority,
            movement_kind="static",
            abilities=stats.abilities,
            activated=not king_tower,
            king_tower=king_tower,
            structure_slot=slot,
            lane_index=lane_index,
            spawn_level=stats.level,
        )

    def _apply_action(self, player: int, action: BattleAction) -> None:
        entry = {
            "time_ms": self.time_ms,
            "player": player,
            "action": {
                "kind": action.kind,
                "hand_slot": action.hand_slot,
                "placement": asdict(action.placement) if action.placement else None,
                "entity_id": action.entity_id,
            },
            "legal": True,
            "reason": "",
        }
        if action.is_noop:
            self.action_log.append(entry)
            return
        if action.kind == "activate_hero":
            hero = self._find_hero_entity(player, preferred_entity_id=action.entity_id)
            if hero is None:
                self._mark_illegal_action(player, entry, "hero_activation_unavailable")
                return
            entry["notes"] = "hero_activation_pending_implementation"
            self.action_log.append(entry)
            return
        legal, reason = self._is_legal_play_action(player, action)
        if not legal:
            self._mark_illegal_action(player, entry, reason)
            return

        player_state = self.players[player]
        card_id = player_state.cycle.hand[action.hand_slot]
        level = player_state.account.effective_level(card_id, self.mode_rules)
        stats = self.patch.card(card_id).resolve(level, level_cap=self.mode_rules.card_level_cap)
        player_state.elixir_fp -= stats.cost * ELIXIR_SCALE
        played_card = player_state.cycle.play(action.hand_slot)
        placement = action.placement or PlacementTile(0, 0)
        self._spawn_from_card(player, played_card, stats, placement)
        entry["played_card"] = played_card
        entry["effective_level"] = stats.level
        self.action_log.append(entry)

    def _is_legal_play_action(self, player: int, action: BattleAction) -> tuple[bool, str]:
        if action.hand_slot < 0 or action.hand_slot >= len(self.players[player].cycle.hand):
            return False, "invalid_hand_slot"
        card_id = self.players[player].cycle.hand[action.hand_slot]
        level = self.players[player].account.effective_level(card_id, self.mode_rules)
        stats = self.patch.card(card_id).resolve(level, level_cap=self.mode_rules.card_level_cap)
        if self.players[player].elixir_fp < stats.cost * ELIXIR_SCALE:
            return False, "insufficient_elixir"
        placement = action.placement
        if placement is None:
            return False, "missing_placement"
        if placement not in self._legal_placements(player, stats):
            return False, "illegal_placement"
        return True, ""

    def _mark_illegal_action(self, player: int, entry: Dict[str, Any], reason: str) -> None:
        self.players[player].illegal_actions += 1
        self._last_illegal_actions[player] += 1
        entry["legal"] = False
        entry["reason"] = reason
        self.action_log.append(entry)

    def _spawn_from_card(
        self, player: int, card_id: str, stats: ResolvedCardStats, placement: PlacementTile
    ) -> None:
        x, y = self.patch.geometry.tile_to_world(placement.x, placement.y)
        if stats.kind == "spell":
            spell = EntityState(
                entity_id=self._reserve_entity_id(),
                owner=player,
                entity_type="spell",
                card_id=card_id,
                card_kind=stats.kind,
                team=player,
                x=x,
                y=y,
                radius=max(stats.spell_radius, SCALE // 10),
                hp=1,
                max_hp=1,
                damage=stats.damage,
                attack_range=0,
                sight_range=0,
                move_speed=0,
                hit_speed_ms=stats.hit_speed_ms,
                attack_timer_ms=0,
                deploy_timer_ms=stats.deploy_time_ms,
                projectile_speed=0,
                splash_radius=stats.splash_radius,
                spell_radius=stats.spell_radius,
                duration_remaining_ms=stats.duration_ms,
                lifetime_remaining_ms=stats.duration_ms,
                tower_damage_percent=stats.tower_damage_percent,
                target_mode=stats.target_mode,
                target_priority=stats.target_priority,
                movement_kind="static",
                abilities=stats.abilities,
                lane_index=self._nearest_bridge_index(x),
                spawn_level=stats.level,
            )
            self.entities[spell.entity_id] = spell
            return

        offsets = _spawn_offsets(stats.spawn_count, stats.spawn_spread)
        for offset_x, offset_y in offsets:
            entity = EntityState(
                entity_id=self._reserve_entity_id(),
                owner=player,
                entity_type="unit",
                card_id=card_id,
                card_kind=stats.kind,
                team=player,
                x=x + offset_x,
                y=y + offset_y,
                radius=stats.collision_radius,
                hp=stats.max_hp,
                max_hp=stats.max_hp,
                damage=stats.damage,
                attack_range=stats.attack_range,
                sight_range=max(stats.sight_range, stats.attack_range),
                move_speed=0 if stats.movement_kind == "static" else stats.move_speed,
                hit_speed_ms=stats.hit_speed_ms,
                attack_timer_ms=stats.first_hit_ms,
                deploy_timer_ms=stats.deploy_time_ms,
                projectile_speed=stats.projectile_speed,
                splash_radius=stats.splash_radius,
                spell_radius=0,
                duration_remaining_ms=stats.duration_ms,
                lifetime_remaining_ms=stats.building_lifetime_ms,
                tower_damage_percent=stats.tower_damage_percent,
                target_mode=stats.target_mode,
                target_priority=stats.target_priority,
                movement_kind=stats.movement_kind,
                abilities=stats.abilities,
                lane_index=self._nearest_bridge_index(x),
                spawn_level=stats.level,
            )
            self.entities[entity.entity_id] = entity

    def _regen_elixir(self, dt_ms: int) -> None:
        phase = self._current_elixir_phase(self.time_ms)
        for player_state in self.players.values():
            player_state.elixir_remainder_fp += (
                dt_ms * ELIXIR_SCALE * phase.multiplier_num
            ) // phase.multiplier_den
            gain = player_state.elixir_remainder_fp // self.mode_rules.elixir_generation_ms
            if gain > 0:
                player_state.elixir_fp = min(10 * ELIXIR_SCALE, player_state.elixir_fp + gain)
                player_state.elixir_remainder_fp %= self.mode_rules.elixir_generation_ms

    def _current_elixir_phase(self, time_ms: int):
        current = self.mode_rules.elixir_phases[0]
        for phase in self.mode_rules.elixir_phases:
            if time_ms >= phase.start_ms:
                current = phase
            else:
                break
        return current

    def _tick_durations(self, dt_ms: int) -> None:
        for entity in self.entities.values():
            if not entity.alive:
                continue
            if entity.deploy_timer_ms > 0:
                entity.deploy_timer_ms = max(0, entity.deploy_timer_ms - dt_ms)
            if entity.attack_timer_ms > 0:
                entity.attack_timer_ms = max(0, entity.attack_timer_ms - dt_ms)
            if entity.lifetime_remaining_ms > 0:
                entity.lifetime_remaining_ms = max(0, entity.lifetime_remaining_ms - dt_ms)
                if entity.lifetime_remaining_ms == 0 and entity.card_kind == "building":
                    entity.hp = 0
            if entity.duration_remaining_ms > 0 and entity.is_spell:
                entity.duration_remaining_ms = max(0, entity.duration_remaining_ms - dt_ms)

    def _tick_spells(self, dt_ms: int) -> None:
        for entity in sorted(self.entities.values(), key=lambda item: item.entity_id):
            if not entity.alive or not entity.is_spell:
                continue
            if entity.deploy_timer_ms > 0:
                continue
            if "pull" in entity.abilities:
                self._tick_tornado(entity, dt_ms)
                if entity.duration_remaining_ms <= 0:
                    entity.hp = 0
                continue
            if entity.spell_applied:
                entity.hp = 0
                continue
            for target in self._enemy_targets(entity.team):
                if distance(entity.x, entity.y, target.x, target.y) <= entity.spell_radius + target.radius:
                    self._deal_damage(
                        target,
                        entity.damage,
                        entity.team,
                        tower_percent=entity.tower_damage_percent,
                    )
            entity.spell_applied = True
            entity.hp = 0

    def _tick_tornado(self, entity: EntityState, dt_ms: int) -> None:
        center_x, center_y = entity.x, entity.y
        duration = max(1, self.patch.card(entity.card_id).duration_ms)
        for target in self._enemy_targets(entity.team):
            if target.is_structure:
                continue
            if distance(center_x, center_y, target.x, target.y) > entity.spell_radius + target.radius:
                continue
            pull_speed = SCALE * 3
            pull_step = max(1, (pull_speed * dt_ms) // 1000)
            target.x, target.y = step_toward(target.x, target.y, center_x, center_y, pull_step)
            if entity.damage > 0:
                tick_damage = max(1, (entity.damage * dt_ms) // duration)
                self._deal_damage(target, tick_damage, entity.team, tower_percent=0)

    def _tick_projectiles(self, dt_ms: int) -> None:
        for entity in sorted(self.entities.values(), key=lambda item: item.entity_id):
            if not entity.alive or not entity.is_projectile:
                continue
            target = self.entities.get(entity.target_id)
            if target is None or not target.alive:
                entity.hp = 0
                continue
            travel = max(1, (entity.projectile_speed * dt_ms) // 1000)
            entity.x, entity.y = step_toward(entity.x, entity.y, target.x, target.y, travel)
            if distance(entity.x, entity.y, target.x, target.y) <= target.radius + max(1, entity.radius):
                self._resolve_projectile_hit(entity, target)
                entity.hp = 0

    def _resolve_projectile_hit(self, projectile: EntityState, target: EntityState) -> None:
        if projectile.splash_radius > 0:
            for splash_target in self._enemy_targets(projectile.source_team):
                if (
                    distance(target.x, target.y, splash_target.x, splash_target.y)
                    <= projectile.splash_radius + splash_target.radius
                ):
                    self._deal_damage(
                        splash_target,
                        projectile.damage,
                        projectile.source_team,
                        tower_percent=projectile.tower_damage_percent,
                    )
            return
        self._deal_damage(
            target,
            projectile.damage,
            projectile.source_team,
            tower_percent=projectile.tower_damage_percent,
        )

    def _tick_units_and_structures(self, dt_ms: int) -> None:
        for entity in sorted(self.entities.values(), key=lambda item: item.entity_id):
            if not entity.alive or entity.is_spell or entity.is_projectile:
                continue
            if entity.deploy_timer_ms > 0:
                continue
            if entity.king_tower and not entity.activated:
                continue
            target = self._pick_target(entity)
            if target is not None and self._in_attack_range(entity, target):
                if entity.attack_timer_ms <= 0:
                    self._perform_attack(entity, target)
                    entity.attack_timer_ms = entity.hit_speed_ms
                    entity.first_attack_pending = False
                continue
            if entity.move_speed > 0:
                self._move_entity(entity, dt_ms, target)

    def _perform_attack(self, attacker: EntityState, target: EntityState) -> None:
        if attacker.projectile_speed > 0:
            projectile = EntityState(
                entity_id=self._reserve_entity_id(),
                owner=attacker.owner,
                entity_type="projectile",
                card_id=attacker.card_id,
                card_kind=attacker.card_kind,
                team=attacker.team,
                x=attacker.x,
                y=attacker.y,
                radius=max(1, attacker.radius // 4),
                hp=1,
                max_hp=1,
                damage=attacker.damage,
                attack_range=0,
                sight_range=0,
                move_speed=0,
                hit_speed_ms=0,
                attack_timer_ms=0,
                deploy_timer_ms=0,
                projectile_speed=attacker.projectile_speed,
                splash_radius=attacker.splash_radius,
                spell_radius=0,
                duration_remaining_ms=0,
                lifetime_remaining_ms=3_000,
                tower_damage_percent=attacker.tower_damage_percent,
                target_mode=attacker.target_mode,
                target_priority=attacker.target_priority,
                movement_kind="static",
                abilities=attacker.abilities,
                target_id=target.entity_id,
                target_x=target.x,
                target_y=target.y,
                source_team=attacker.team,
                source_entity_id=attacker.entity_id,
                lane_index=attacker.lane_index,
                spawn_level=attacker.spawn_level,
            )
            self.entities[projectile.entity_id] = projectile
            return
        self._deal_damage(
            target,
            attacker.damage,
            attacker.team,
            tower_percent=attacker.tower_damage_percent,
        )

    def _deal_damage(
        self,
        target: EntityState,
        raw_damage: int,
        source_team: int,
        *,
        tower_percent: int,
    ) -> int:
        damage = max(0, raw_damage)
        if target.is_structure:
            damage = (damage * tower_percent) // 100
        if damage <= 0:
            return 0
        before = target.hp
        target.hp = max(0, target.hp - damage)
        dealt = before - target.hp
        if dealt > 0:
            self.players[source_team].step_damage_dealt += dealt
            self.players[target.team].step_damage_taken += dealt
        if target.king_tower and dealt > 0:
            target.activated = True
        return dealt

    def _move_entity(self, entity: EntityState, dt_ms: int, target: EntityState | None) -> None:
        dest_x, dest_y = self._movement_destination(entity, target)
        step = max(1, (entity.move_speed * dt_ms) // 1000)
        entity.x, entity.y = step_toward(entity.x, entity.y, dest_x, dest_y, step)
        max_x = self.patch.geometry.width_tiles * SCALE - SCALE // 2
        max_y = self.patch.geometry.height_tiles * SCALE - SCALE // 2
        entity.x = clamp(entity.x, SCALE // 2, max_x)
        entity.y = clamp(entity.y, SCALE // 2, max_y)

    def _movement_destination(self, entity: EntityState, target: EntityState | None) -> tuple[int, int]:
        geometry = self.patch.geometry
        if target is not None:
            return target.x, target.y
        if entity.movement_kind == "air":
            king = self.entities[self.players[1 - entity.team].king_tower_id]
            return king.x, king.y
        bridge_x = geometry.bridge_columns[entity.lane_index]
        bottom_pre = geometry.tile_to_world(bridge_x, geometry.river_rows[1] + 1)
        top_post = geometry.tile_to_world(bridge_x, geometry.river_rows[0] - 1)
        if entity.team == 0:
            if entity.y > bottom_pre[1]:
                return bottom_pre
            if entity.y > top_post[1]:
                return top_post
            enemy_lane_tower = self.entities.get(self.players[1].tower_ids[entity.lane_index])
            if enemy_lane_tower is not None and enemy_lane_tower.alive:
                return enemy_lane_tower.x, enemy_lane_tower.y
            king = self.entities[self.players[1].king_tower_id]
            if entity.y > geometry.tile_to_world(bridge_x, geometry.top_princess_row)[1]:
                return geometry.tile_to_world(bridge_x, geometry.top_princess_row)
            return king.x, king.y
        top_pre = geometry.tile_to_world(bridge_x, geometry.river_rows[0] - 1)
        bottom_post = geometry.tile_to_world(bridge_x, geometry.river_rows[1] + 1)
        if entity.y < top_pre[1]:
            return top_pre
        if entity.y < bottom_post[1]:
            return bottom_post
        enemy_lane_tower = self.entities.get(self.players[0].tower_ids[entity.lane_index])
        if enemy_lane_tower is not None and enemy_lane_tower.alive:
            return enemy_lane_tower.x, enemy_lane_tower.y
        king = self.entities[self.players[0].king_tower_id]
        if entity.y < geometry.tile_to_world(bridge_x, geometry.bottom_princess_row)[1]:
            return geometry.tile_to_world(bridge_x, geometry.bottom_princess_row)
        return king.x, king.y

    def _pick_target(self, attacker: EntityState) -> EntityState | None:
        sight = max(attacker.sight_range, attacker.attack_range)
        candidates: list[EntityState] = []
        for target in self._enemy_targets(attacker.team):
            if attacker.target_mode == "ground" and target.movement_kind == "air":
                continue
            if attacker.target_mode == "air" and target.movement_kind != "air":
                continue
            if attacker.target_mode == "buildings" and not target.is_building:
                continue
            if attacker.target_mode == "towers" and not target.is_structure:
                continue
            if distance(attacker.x, attacker.y, target.x, target.y) <= sight + target.radius:
                candidates.append(target)
        if not candidates:
            return None
        if attacker.target_priority == "buildings":
            building_candidates = [target for target in candidates if target.is_building]
            if building_candidates:
                candidates = building_candidates
        elif attacker.target_priority == "towers":
            tower_candidates = [target for target in candidates if target.is_structure]
            if tower_candidates:
                candidates = tower_candidates
        return min(
            candidates,
            key=lambda item: (
                distance(attacker.x, attacker.y, item.x, item.y),
                item.hp,
                item.entity_id,
            ),
        )

    def _enemy_targets(self, team: int) -> list[EntityState]:
        return [
            entity
            for entity in self.entities.values()
            if entity.alive and not entity.is_projectile and not entity.is_spell and entity.team != team
        ]

    def _in_attack_range(self, attacker: EntityState, target: EntityState) -> bool:
        return (
            distance(attacker.x, attacker.y, target.x, target.y)
            <= attacker.attack_range + target.radius + attacker.radius
        )

    def _settle_collisions(self) -> None:
        movable = [
            entity
            for entity in self.entities.values()
            if entity.alive and entity.move_speed > 0 and not entity.is_projectile and not entity.is_spell
        ]
        for index, first in enumerate(movable):
            for second in movable[index + 1 :]:
                if not overlaps(first.x, first.y, first.radius, second.x, second.y, second.radius):
                    continue
                (ax, ay), (bx, by) = separate_points(
                    first.x, first.y, first.radius, second.x, second.y, second.radius
                )
                first.x, first.y = ax, ay
                second.x, second.y = bx, by

    def _cleanup_dead_entities(self) -> None:
        dead_ids = [entity_id for entity_id, entity in self.entities.items() if not entity.alive]
        for entity_id in dead_ids:
            entity = self.entities.pop(entity_id, None)
            if entity is None or not entity.is_structure:
                continue
            if entity.structure_slot.startswith("princess"):
                self.players[1 - entity.team].crown_count += 1
            elif entity.king_tower:
                self.players[1 - entity.team].crown_count += 1
                self.done = True
                self.winner = 1 - entity.team
                self.done_reason = "king_tower_destroyed"

    def _check_terminal(self) -> None:
        if self.done:
            return
        total_ms = self.mode_rules.max_match_ms + self.mode_rules.overtime_ms
        if self.time_ms < total_ms:
            return
        self.done = True
        left_hp = self._remaining_structure_hp(0)
        right_hp = self._remaining_structure_hp(1)
        if left_hp > right_hp:
            self.winner = 0
        elif right_hp > left_hp:
            self.winner = 1
        else:
            self.winner = None
        self.done_reason = "tiebreaker"

    def _remaining_structure_hp(self, player: int) -> int:
        hp = 0
        for tower_id in self.players[player].tower_ids + [self.players[player].king_tower_id]:
            tower = self.entities.get(tower_id)
            if tower is not None and tower.alive:
                hp += tower.hp
        return hp

    def _compute_rewards(self) -> Dict[int, float]:
        rewards: Dict[int, float] = {}
        for player_id, player_state in self.players.items():
            reward = (player_state.step_damage_dealt - player_state.step_damage_taken) / 4000.0
            reward -= 0.05 * self._last_illegal_actions[player_id]
            rewards[player_id] = reward
        if self.done and self.winner in (0, 1):
            rewards[self.winner] += 1.0
            rewards[1 - self.winner] -= 1.0
        return rewards

    def _build_player_observation(self, player_id: int) -> Dict[str, Any]:
        enemy_id = 1 - player_id
        player_state = self.players[player_id]
        enemy_state = self.players[enemy_id]
        structure_hp = self._structure_hp_norm(player_id)
        enemy_structure_hp = self._structure_hp_norm(enemy_id)
        hand = list(player_state.cycle.hand)
        preview = player_state.cycle.preview()
        vector: list[float] = [
            player_state.elixir_fp / (10 * ELIXIR_SCALE),
            enemy_state.elixir_fp / (10 * ELIXIR_SCALE),
            self._remaining_match_ms()
            / max(1, self.mode_rules.max_match_ms + self.mode_rules.overtime_ms),
            *structure_hp,
            *enemy_structure_hp,
        ]
        card_count = max(1, len(self._card_id_to_idx))
        for card_id in hand:
            vector.append(self._card_id_to_idx.get(card_id, 0) / card_count)
            vector.append(
                player_state.account.effective_level(card_id, self.mode_rules)
                / max(1, self.patch.card(card_id).max_level)
            )
        vector.append(self._card_id_to_idx.get(preview or "", 0) / card_count)

        structured_entities: list[Dict[str, Any]] = []
        for entity in self._visible_entities_for_player(player_id)[:32]:
            structured_entities.append(
                {
                    "id": entity.entity_id,
                    "team": entity.team,
                    "card_id": entity.card_id,
                    "entity_type": entity.entity_type,
                    "card_kind": entity.card_kind,
                    "x": entity.x / (self.patch.geometry.width_tiles * SCALE),
                    "y": entity.y / (self.patch.geometry.height_tiles * SCALE),
                    "hp_norm": entity.hp / max(1, entity.max_hp),
                    "king_tower": entity.king_tower,
                }
            )
            vector.extend(
                [
                    1.0 if entity.team == player_id else -1.0,
                    self._card_id_to_idx.get(entity.card_id, 0) / card_count,
                    entity.x / (self.patch.geometry.width_tiles * SCALE),
                    entity.y / (self.patch.geometry.height_tiles * SCALE),
                    entity.hp / max(1, entity.max_hp),
                    1.0 if entity.is_structure else 0.0,
                    1.0 if entity.movement_kind == "air" else 0.0,
                    1.0 if entity.king_tower else 0.0,
                ]
            )
        missing = max(0, 32 - len(structured_entities))
        vector.extend([0.0] * (missing * 8))
        return {
            "vector": vector,
            "structured": {
                "time_ms": self.time_ms,
                "hand": hand,
                "preview": preview,
                "elixir": {
                    "self": player_state.elixir_fp / ELIXIR_SCALE,
                    "enemy": enemy_state.elixir_fp / ELIXIR_SCALE,
                },
                "structure_hp_norm": {"self": structure_hp, "enemy": enemy_structure_hp},
                "entities": structured_entities,
            },
        }

    def _visible_entities_for_player(self, player_id: int) -> list[EntityState]:
        _ = player_id
        entities = [
            entity
            for entity in self.entities.values()
            if entity.alive and not entity.is_projectile and not entity.is_spell
        ]
        entities.sort(key=lambda entity: (entity.entity_id,))
        return entities

    def _structure_hp_norm(self, player: int) -> list[float]:
        result: list[float] = []
        for tower_id in self.players[player].tower_ids:
            tower = self.entities.get(tower_id)
            result.append(0.0 if tower is None else tower.hp / max(1, tower.max_hp))
        king = self.entities.get(self.players[player].king_tower_id)
        result.append(0.0 if king is None else king.hp / max(1, king.max_hp))
        return result

    def _remaining_match_ms(self) -> int:
        total_ms = self.mode_rules.max_match_ms + self.mode_rules.overtime_ms
        return max(0, total_ms - self.time_ms)

    def _reserve_entity_id(self) -> int:
        entity_id = self.next_entity_id
        self.next_entity_id += 1
        return entity_id

    def _legal_placements(self, player: int, stats: ResolvedCardStats) -> list[PlacementTile]:
        geometry = self.patch.geometry
        placements: list[PlacementTile] = []
        if stats.kind == "spell":
            rows = range(0, geometry.height_tiles)
        else:
            rows = geometry.deployment_rows(player)
        for y_tile in rows:
            for x_tile in range(geometry.width_tiles):
                if stats.kind != "spell" and geometry.is_river(x_tile, y_tile):
                    continue
                if stats.kind in {"troop", "building", "champion", "hero"} and self._tile_overlaps_structure(
                    x_tile, y_tile, stats.collision_radius
                ):
                    continue
                placements.append(PlacementTile(x=x_tile, y=y_tile))
        return placements

    def _tile_overlaps_structure(self, x_tile: int, y_tile: int, radius: int) -> bool:
        x, y = self.patch.geometry.tile_to_world(x_tile, y_tile)
        for entity in self.entities.values():
            if not entity.alive or not entity.is_structure:
                continue
            if overlaps(x, y, radius, entity.x, entity.y, entity.radius):
                return True
        return False

    def _find_hero_entity(self, player: int, preferred_entity_id: int = -1) -> EntityState | None:
        if preferred_entity_id >= 0:
            entity = self.entities.get(preferred_entity_id)
            if entity is not None and entity.alive and entity.team == player and entity.card_kind == "hero":
                return entity
        for entity in self.entities.values():
            if entity.alive and entity.team == player and entity.card_kind == "hero":
                return entity
        return None

    def _nearest_bridge_index(self, x_fp: int) -> int:
        bridge_world = [self.patch.geometry.tile_to_world(x_tile, 0)[0] for x_tile in self.patch.geometry.bridge_columns]
        return 0 if abs(x_fp - bridge_world[0]) <= abs(x_fp - bridge_world[1]) else 1

    def _render_debug(self) -> str:
        return (
            f"t={self.time_ms}ms "
            f"p0_elixir={self.players[0].elixir_fp / ELIXIR_SCALE:.1f} "
            f"p1_elixir={self.players[1].elixir_fp / ELIXIR_SCALE:.1f} "
            f"entities={len(self.entities)} winner={self.winner}"
        )

    def _render_vision(self) -> Any:
        width = self.patch.geometry.width_tiles * 8
        height = self.patch.geometry.height_tiles * 8
        try:
            import numpy as np
        except ImportError:
            return [[[0, 0, 0] for _ in range(width)] for _ in range(height)]
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, :] = (26, 78, 42)
        river_start = self.patch.geometry.river_rows[0] * 8
        river_end = (self.patch.geometry.river_rows[1] + 1) * 8
        frame[river_start:river_end, :, :] = (44, 99, 156)
        for x_tile in self.patch.geometry.bridge_columns:
            x0 = x_tile * 8
            frame[river_start:river_end, x0 : x0 + 8, :] = (154, 122, 72)
        for entity in self.entities.values():
            if not entity.alive or entity.is_projectile or entity.is_spell:
                continue
            px = max(0, min(width - 1, entity.x * width // (self.patch.geometry.width_tiles * SCALE)))
            py = max(0, min(height - 1, entity.y * height // (self.patch.geometry.height_tiles * SCALE)))
            color = (90, 180, 255) if entity.team == 0 else (255, 120, 90)
            if entity.is_structure:
                color = (232, 212, 120) if entity.team == 0 else (214, 170, 98)
            frame[max(0, py - 2) : min(height, py + 3), max(0, px - 2) : min(width, px + 3)] = color
        return frame


def _spawn_offsets(count: int, spread: int) -> list[tuple[int, int]]:
    if count <= 1:
        return [(0, 0)]
    offsets: list[tuple[int, int]] = []
    center = (count - 1) / 2.0
    for index in range(count):
        offset = int(round((index - center) * spread))
        offsets.append((offset, 0))
    return offsets


__all__ = ["BattleMatch", "EntityState", "PlayerBattleState"]
