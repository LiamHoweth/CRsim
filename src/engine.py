from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from .actions import NO_OP_CARD_INDEX, PlayCardAction, parse_action
from .entities import Base, Entity, Projectile, SpellEffect, Tower, Unit, distance
from .game_config import CardTemplate, GameConfig
from .state import GameState


class GameEngine:
    def __init__(self, config: Optional[GameConfig] = None, seed: int = 0) -> None:
        self.config = config or GameConfig()
        self.config.validate_default_deck()
        self.seed = seed
        self.state = GameState.new_match(config=self.config, seed=seed)
        self._card_id_to_idx = {
            card_id: index for index, card_id in enumerate(sorted(self.config.all_card_ids()))
        }
        self._last_step_illegal_actions = {0: 0, 1: 0}

    def reset(self, seed: Optional[int] = None) -> Dict[str, Any]:
        self.seed = self.seed if seed is None else seed
        self.state = GameState.new_match(config=self.config, seed=self.seed)
        self._last_step_illegal_actions = {0: 0, 1: 0}
        return self.get_observation()

    def clone(self) -> "GameEngine":
        return copy.deepcopy(self)

    def get_legal_actions(self, player: int) -> List[PlayCardAction]:
        legal = [PlayCardAction.noop()]
        player_state = self.state.players[player]
        for hand_idx, card in enumerate(player_state.hand.cards):
            template = self.config.scaled_template(card.card_id, card.level)
            if player_state.energy + 1e-9 < template.cost:
                continue
            for lane in (0, 1):
                for x_bucket in range(self.config.x_buckets):
                    legal.append(PlayCardAction(card_index=hand_idx, lane=lane, x_bucket=x_bucket))
        return legal

    def step(
        self, action_left: Any, action_right: Any
    ) -> Tuple[Dict[str, Any], Dict[int, float], bool, Dict[str, Any]]:
        if self.state.done:
            obs = self.get_observation()
            return obs, {0: 0.0, 1: 0.0}, True, {"warning": "match_already_done"}

        dt = self.config.tick_dt
        self._last_step_illegal_actions = {0: 0, 1: 0}

        for player_state in self.state.players.values():
            player_state.reset_step_counters()

        parsed_actions = {
            0: parse_action(action_left),
            1: parse_action(action_right),
        }

        self._apply_action(player=0, action=parsed_actions[0])
        self._apply_action(player=1, action=parsed_actions[1])
        self._regen_energy(dt)
        self._tick_units(dt)
        self._tick_towers(dt)
        self._tick_projectiles(dt)
        self._tick_spell_effects(dt)
        self._cleanup_dead_entities()

        self.state.time_s = self.config.quantize(self.state.time_s + dt)
        self.state.step_count += 1
        self._check_terminal()

        rewards = self._compute_rewards()
        obs = self.get_observation()
        info = {
            "winner": self.state.winner,
            "time_s": self.state.time_s,
            "step_count": self.state.step_count,
            "illegal_actions_step": dict(self._last_step_illegal_actions),
            "done_reason": self._done_reason(),
            "action_log_size": len(self.state.action_log),
        }
        return obs, rewards, self.state.done, info

    def serialize_state(self) -> Dict[str, Any]:
        return self.state.to_dict()

    def serialize_replay(self) -> Dict[str, Any]:
        return {
            "seed": self.state.seed,
            "tick_dt": self.config.tick_dt,
            "actions": copy.deepcopy(self.state.action_log),
        }

    def render(self, mode: str = "human") -> Any:
        if mode == "human":
            summary = (
                f"t={self.state.time_s:6.2f}s "
                f"p0_base={self._base_hp(0):7.1f} "
                f"p1_base={self._base_hp(1):7.1f} "
                f"entities={len(self.state.entities)}"
            )
            print(summary)
            return summary
        if mode == "rgb_array":
            return self._render_rgb_array()
        raise ValueError(f"Unsupported render mode: {mode}")

    def get_observation(self) -> Dict[str, Any]:
        return {
            "player_0": self._build_player_observation(0),
            "player_1": self._build_player_observation(1),
            "time_remaining_s": max(0.0, self.config.max_match_time_s - self.state.time_s),
            "done": self.state.done,
            "winner": self.state.winner,
        }

    def _apply_action(self, player: int, action: PlayCardAction) -> None:
        player_state = self.state.players[player]
        now = self.state.time_s
        action_entry = {
            "step": self.state.step_count,
            "time_s": now,
            "player": player,
            "action": asdict(action),
            "seed": self.state.seed,
            "legal": True,
            "reason": "",
        }
        if action.is_noop:
            self.state.action_log.append(action_entry)
            return

        legal, reason = self._is_legal_action(player, action)
        if not legal:
            self._mark_illegal_action(player, action_entry, reason)
            return

        card = player_state.hand.get(action.card_index)
        template = self.config.scaled_template(card.card_id, card.level)

        player_state.energy = self.config.quantize(max(0.0, player_state.energy - template.cost))
        played_card = player_state.hand.play(action.card_index)

        x = self.config.x_bucket_to_pos(team=player, bucket=action.x_bucket)
        lane = 0 if action.lane == 0 else 1
        y_center = self.config.lane_index_to_y(lane)

        if template.is_spell:
            spell = SpellEffect(
                entity_id=self.state.reserve_entity_id(),
                kind="spell_effect",
                team=player,
                lane=lane,
                x=x,
                y=y_center,
                radius=0.0,
                hp=1.0,
                max_hp=1.0,
                template_id=template.card_id,
                cast_time_remaining=template.cast_time,
                radius_effect=template.spell_radius,
                damage=template.spell_damage,
                slow_multiplier=template.slow_multiplier,
                slow_duration=template.slow_duration,
                stun_duration=template.stun_duration,
            )
            self.state.add_entity(spell)
        else:
            offsets = self._spawn_offsets(template.spawn_count)
            for offset in offsets:
                unit = self._build_unit_from_template(
                    team=player,
                    lane=lane,
                    x=x,
                    y=y_center + offset,
                    template=template,
                    now=now,
                )
                self.state.add_entity(unit)

        action_entry["played_card"] = {"card_id": played_card.card_id, "level": played_card.level}
        self.state.action_log.append(action_entry)

    def _is_legal_action(self, player: int, action: PlayCardAction) -> Tuple[bool, str]:
        if action.card_index == NO_OP_CARD_INDEX:
            return True, ""
        if action.lane not in (0, 1):
            return False, "lane_out_of_range"
        if action.x_bucket < 0 or action.x_bucket >= self.config.x_buckets:
            return False, "x_bucket_out_of_range"
        hand = self.state.players[player].hand.cards
        if action.card_index < 0 or action.card_index >= len(hand):
            return False, "invalid_card_index"
        card = hand[action.card_index]
        template = self.config.scaled_template(card.card_id, card.level)
        if self.state.players[player].energy + 1e-9 < template.cost:
            return False, "insufficient_energy"
        return True, ""

    def _mark_illegal_action(
        self, player: int, action_entry: Dict[str, Any], reason: str
    ) -> None:
        self.state.players[player].illegal_actions += 1
        self._last_step_illegal_actions[player] += 1
        action_entry["legal"] = False
        action_entry["reason"] = reason
        self.state.action_log.append(action_entry)

    def _spawn_offsets(self, count: int) -> List[float]:
        if count <= 1:
            return [0.0]
        spacing = 0.33
        center = (count - 1) / 2.0
        return [self.config.quantize((i - center) * spacing) for i in range(count)]

    def _build_unit_from_template(
        self,
        *,
        team: int,
        lane: int,
        x: float,
        y: float,
        template: CardTemplate,
        now: float,
    ) -> Unit:
        y = max(-self.config.arena_half_width + 1.0, min(self.config.arena_half_width - 1.0, y))
        unit = Unit(
            entity_id=self.state.reserve_entity_id(),
            kind="unit",
            team=team,
            lane=lane,
            x=x,
            y=y,
            radius=template.radius,
            hp=template.hp,
            max_hp=template.hp,
            is_flying=template.is_flying,
            is_building=template.is_building,
            template_id=template.card_id,
            attack_damage=template.damage,
            attack_range=template.attack_range,
            attack_cooldown=template.attack_cooldown if template.attack_cooldown > 0 else 1.0,
            attack_timer=0.0,
            move_speed=0.0 if template.is_building else template.move_speed,
            target_type=template.target,
            projectile_speed=template.projectile_speed,
            splash_radius=template.splash_radius,
            shield_ratio=template.shield_ratio,
            dash_bonus_damage=template.dash_bonus_damage,
            dash_distance=template.dash_distance,
            anti_air_bonus=template.anti_air_bonus,
            death_bomb_damage=template.death_bomb_damage,
            death_bomb_radius=template.death_bomb_radius,
            taunt_radius=template.taunt_radius,
            heal_per_second=template.heal_per_second,
            heal_pulse=template.heal_pulse,
            heal_interval=template.heal_interval,
            heal_timer=template.heal_interval if template.heal_interval > 0 else 0.0,
            invis_until=now + template.invis_duration,
        )
        return unit
    def _regen_energy(self, dt: float) -> None:
        for player in self.state.players.values():
            player.energy_regen_timer += dt
            while player.energy_regen_timer + 1e-9 >= self.config.energy_regen_interval_s:
                player.energy_regen_timer -= self.config.energy_regen_interval_s
                player.energy = min(self.config.max_energy, player.energy + 1.0)
            player.energy = self.config.quantize(player.energy)
            player.energy_regen_timer = self.config.quantize(player.energy_regen_timer)

    def _tick_units(self, dt: float) -> None:
        now = self.state.time_s
        for entity in sorted(self.state.entities.values(), key=lambda item: item.entity_id):
            if not isinstance(entity, Unit) or not entity.alive:
                continue

            entity.attack_timer = max(0.0, entity.attack_timer - dt)

            if entity.heal_per_second > 0:
                self._apply_heal_aura(entity, dt)
            if entity.heal_interval > 0:
                entity.heal_timer -= dt
                if entity.heal_timer <= 0:
                    self._apply_heal_pulse(entity)
                    entity.heal_timer += entity.heal_interval

            if entity.attack_damage <= 0 and entity.move_speed <= 0:
                continue

            target = self._find_target(entity)

            if target and entity.attack_timer <= 0 and not entity.is_stunned(now):
                damage = entity.attack_damage
                if entity.dash_bonus_damage > 0:
                    dist = distance(entity, target)
                    if dist <= entity.attack_range + entity.dash_distance and dist > entity.attack_range:
                        damage *= 1.0 + entity.dash_bonus_damage
                if entity.anti_air_bonus > 0 and target.is_flying:
                    damage *= 1.0 + entity.anti_air_bonus
                self._perform_attack(entity, target, damage)
                entity.attack_timer = entity.attack_cooldown
                continue

            if target is None and entity.move_speed > 0 and not entity.is_stunned(now):
                speed_units = entity.move_speed * 0.03 * entity.speed_multiplier(now)
                direction = 1.0 if entity.team == 0 else -1.0
                entity.x = self.config.quantize(
                    max(0.0, min(self.config.arena_length, entity.x + direction * speed_units * dt))
                )

    def _tick_towers(self, dt: float) -> None:
        for entity in sorted(self.state.entities.values(), key=lambda item: item.entity_id):
            if not isinstance(entity, (Tower, Base)) or not entity.alive:
                continue
            entity.attack_timer = max(0.0, entity.attack_timer - dt)
            if entity.attack_damage <= 0 or entity.attack_timer > 0:
                continue
            target = self._find_target(entity)
            if target is None:
                continue
            self._perform_attack(entity, target, entity.attack_damage)
            entity.attack_timer = entity.attack_cooldown

    def _tick_projectiles(self, dt: float) -> None:
        for entity in sorted(self.state.entities.values(), key=lambda item: item.entity_id):
            if not isinstance(entity, Projectile) or not entity.alive:
                continue

            entity.remaining_life -= dt
            if entity.remaining_life <= 0:
                entity.hp = 0.0
                continue

            target = self.state.entities.get(entity.target_id)
            if target is None or not target.alive:
                entity.hp = 0.0
                continue

            dist = distance(entity, target)
            travel = entity.speed * 0.06 * dt
            if dist <= travel + target.radius:
                self._resolve_projectile_hit(entity, target)
                entity.hp = 0.0
            else:
                if dist > 1e-9:
                    entity.x = self.config.quantize(
                        entity.x + (target.x - entity.x) * (travel / dist)
                    )
                    entity.y = self.config.quantize(
                        entity.y + (target.y - entity.y) * (travel / dist)
                    )

    def _tick_spell_effects(self, dt: float) -> None:
        for entity in sorted(self.state.entities.values(), key=lambda item: item.entity_id):
            if not isinstance(entity, SpellEffect) or not entity.alive:
                continue

            entity.cast_time_remaining -= dt
            if entity.cast_time_remaining > 0 or entity.applied:
                continue

            for target in self._enemy_targetables(entity.team):
                if distance(entity, target) <= entity.radius_effect + target.radius:
                    self._deal_damage(target, entity.damage, source_team=entity.team)
                    self._apply_status_effects(
                        target=target,
                        slow_multiplier=entity.slow_multiplier,
                        slow_duration=entity.slow_duration,
                        stun_duration=entity.stun_duration,
                    )
            entity.applied = True
            entity.hp = 0.0

    def _perform_attack(self, attacker: Entity, target: Entity, damage: float) -> None:
        projectile_speed = float(getattr(attacker, "projectile_speed", 0.0))
        splash_radius = float(getattr(attacker, "splash_radius", 0.0))
        slow_multiplier = 1.0
        slow_duration = 0.0
        stun_duration = 0.0
        if isinstance(attacker, Unit):
            template = self.config.card_templates.get(attacker.template_id)
            if template:
                slow_multiplier = template.slow_multiplier
                slow_duration = template.slow_duration
                stun_duration = template.stun_duration

        if projectile_speed > 0:
            projectile = Projectile(
                entity_id=self.state.reserve_entity_id(),
                kind="projectile",
                team=attacker.team,
                lane=attacker.lane,
                x=attacker.x,
                y=attacker.y,
                radius=0.1,
                hp=1.0,
                max_hp=1.0,
                source_team=attacker.team,
                target_id=target.entity_id,
                damage=damage,
                speed=projectile_speed,
                splash_radius=splash_radius,
                slow_multiplier=slow_multiplier,
                slow_duration=slow_duration,
                stun_duration=stun_duration,
            )
            self.state.add_entity(projectile)
            return

        self._deal_damage(target, damage, source_team=attacker.team)
        self._apply_status_effects(
            target=target,
            slow_multiplier=slow_multiplier,
            slow_duration=slow_duration,
            stun_duration=stun_duration,
        )

    def _resolve_projectile_hit(self, projectile: Projectile, primary_target: Entity) -> None:
        if projectile.splash_radius > 0:
            for target in self._enemy_targetables(projectile.source_team):
                if distance(primary_target, target) <= projectile.splash_radius + target.radius:
                    self._deal_damage(target, projectile.damage, source_team=projectile.source_team)
                    self._apply_status_effects(
                        target=target,
                        slow_multiplier=projectile.slow_multiplier,
                        slow_duration=projectile.slow_duration,
                        stun_duration=projectile.stun_duration,
                    )
            return
        self._deal_damage(primary_target, projectile.damage, source_team=projectile.source_team)
        self._apply_status_effects(
            target=primary_target,
            slow_multiplier=projectile.slow_multiplier,
            slow_duration=projectile.slow_duration,
            stun_duration=projectile.stun_duration,
        )

    def _apply_status_effects(
        self,
        *,
        target: Entity,
        slow_multiplier: float,
        slow_duration: float,
        stun_duration: float,
    ) -> None:
        if not isinstance(target, Unit):
            return
        now = self.state.time_s
        if slow_duration > 0 and slow_multiplier < 1.0:
            target.slow_multiplier = min(target.slow_multiplier, slow_multiplier)
            target.slow_until = max(target.slow_until, now + slow_duration)
        if stun_duration > 0:
            target.stun_until = max(target.stun_until, now + stun_duration)

    def _deal_damage(self, target: Entity, raw_damage: float, source_team: int) -> float:
        damage = max(0.0, raw_damage)
        if isinstance(target, Unit) and target.shield_ratio > 0:
            damage *= 1.0 - target.shield_ratio
        before = target.hp
        target.hp = self.config.quantize(max(0.0, target.hp - damage))
        dealt = before - target.hp
        if dealt > 0:
            self.state.players[source_team].step_damage_dealt += dealt
            self.state.players[target.team].step_damage_taken += dealt
        return dealt

    def _apply_heal_aura(self, healer: Unit, dt: float) -> None:
        heal_amount = healer.heal_per_second * dt
        if heal_amount <= 0:
            return
        for ally in self._friendly_units(healer.team):
            if ally.entity_id == healer.entity_id:
                continue
            if distance(healer, ally) <= 3.0 + ally.radius:
                ally.hp = self.config.quantize(min(ally.max_hp, ally.hp + heal_amount))

    def _apply_heal_pulse(self, healer: Unit) -> None:
        if healer.heal_pulse <= 0:
            return
        candidates = [
            ally
            for ally in self._friendly_units(healer.team)
            if ally.entity_id != healer.entity_id and distance(healer, ally) <= 3.0 + ally.radius
        ]
        if not candidates:
            return
        target = min(candidates, key=lambda unit: unit.hp / max(1.0, unit.max_hp))
        target.hp = self.config.quantize(min(target.max_hp, target.hp + healer.heal_pulse))
    def _find_target(self, attacker: Entity) -> Optional[Entity]:
        attack_range = float(getattr(attacker, "attack_range", 0.0))
        if attack_range <= 0:
            return None
        target_type = str(getattr(attacker, "target_type", "any"))

        taunted_target = self._find_taunted_target(attacker, attack_range)
        if taunted_target is not None:
            return taunted_target

        candidates: List[Entity] = []
        for target in self._enemy_targetables(attacker.team):
            if attacker.lane in (0, 1) and target.lane in (0, 1) and attacker.lane != target.lane:
                continue
            if isinstance(attacker, Tower) and attacker.lane in (0, 1) and target.lane != attacker.lane:
                continue
            if not self._target_matches(target_type, target):
                continue
            if distance(attacker, target) <= attack_range + target.radius + attacker.radius:
                candidates.append(target)
        if not candidates:
            return None
        return min(candidates, key=lambda item: (distance(attacker, item), item.hp, item.entity_id))

    def _find_taunted_target(self, attacker: Entity, attack_range: float) -> Optional[Entity]:
        if isinstance(attacker, Unit) and attacker.is_flying:
            return None
        sentinel_candidates: List[Unit] = []
        for target in self._enemy_targetables(attacker.team):
            if not isinstance(target, Unit):
                continue
            if target.template_id != "rock_sentinel":
                continue
            if target.taunt_radius <= 0:
                continue
            if distance(attacker, target) <= min(attack_range + target.radius + attacker.radius, target.taunt_radius):
                sentinel_candidates.append(target)
        if not sentinel_candidates:
            return None
        return min(sentinel_candidates, key=lambda unit: (distance(attacker, unit), unit.entity_id))

    def _target_matches(self, target_type: str, target: Entity) -> bool:
        if target_type == "any":
            return True
        if target_type == "tower":
            return isinstance(target, (Tower, Base))
        if target_type == "building":
            return isinstance(target, (Tower, Base)) or target.is_building
        if target_type == "troop":
            return isinstance(target, Unit) and not target.is_building
        return True

    def _enemy_targetables(self, team: int) -> List[Entity]:
        now = self.state.time_s
        output: List[Entity] = []
        for entity in self.state.entities.values():
            if not entity.alive or entity.team == team:
                continue
            if isinstance(entity, (Projectile, SpellEffect)):
                continue
            if isinstance(entity, Unit) and not entity.can_be_targeted(now):
                continue
            output.append(entity)
        return output

    def _friendly_units(self, team: int) -> List[Unit]:
        return [
            entity
            for entity in self.state.entities.values()
            if isinstance(entity, Unit) and entity.team == team and entity.alive
        ]

    def _cleanup_dead_entities(self) -> None:
        dead_ids = [
            entity.entity_id
            for entity in self.state.entities.values()
            if not entity.alive
        ]
        if not dead_ids:
            return

        for entity_id in dead_ids:
            entity = self.state.entities.get(entity_id)
            if isinstance(entity, Unit) and entity.death_bomb_damage > 0:
                for target in self._enemy_targetables(entity.team):
                    if distance(entity, target) <= entity.death_bomb_radius + target.radius:
                        self._deal_damage(target, entity.death_bomb_damage, source_team=entity.team)

        for entity_id in dead_ids:
            self.state.remove_entity(entity_id)

    def _check_terminal(self) -> None:
        base0 = self.state.entities.get(self.state.players[0].base_id)
        base1 = self.state.entities.get(self.state.players[1].base_id)
        base0_alive = base0 is not None and base0.alive
        base1_alive = base1 is not None and base1.alive

        if not base0_alive and not base1_alive:
            self.state.done = True
            self.state.winner = None
            return
        if not base0_alive:
            self.state.done = True
            self.state.winner = 1
            return
        if not base1_alive:
            self.state.done = True
            self.state.winner = 0
            return

        if self.state.time_s + 1e-9 >= self.config.max_match_time_s:
            self.state.done = True
            total0 = self._total_structure_hp(0)
            total1 = self._total_structure_hp(1)
            if total0 > total1:
                self.state.winner = 0
            elif total1 > total0:
                self.state.winner = 1
            else:
                self.state.winner = None

    def _compute_rewards(self) -> Dict[int, float]:
        rewards: Dict[int, float] = {}
        for player_id, player in self.state.players.items():
            reward = self.config.damage_reward_scale * (
                player.step_damage_dealt - player.step_damage_taken
            )
            reward -= self.config.illegal_action_penalty * self._last_step_illegal_actions[player_id]
            rewards[player_id] = reward

        if self.state.done:
            if self.state.winner in (0, 1):
                loser = 1 - self.state.winner
                rewards[self.state.winner] += self.config.win_reward
                rewards[loser] += self.config.loss_reward
        return rewards

    def _done_reason(self) -> str:
        if not self.state.done:
            return ""
        if self.state.time_s >= self.config.max_match_time_s:
            return "timeout"
        if self.state.winner is None:
            return "double_ko"
        return "base_destroyed"

    def _base_hp(self, player: int) -> float:
        base = self.state.entities.get(self.state.players[player].base_id)
        if base is None:
            return 0.0
        return base.hp

    def _total_structure_hp(self, player: int) -> float:
        player_state = self.state.players[player]
        hp = 0.0
        base = self.state.entities.get(player_state.base_id)
        if base is not None:
            hp += base.hp
        for tower_id in player_state.tower_ids:
            tower = self.state.entities.get(tower_id)
            if tower is not None:
                hp += tower.hp
        return hp

    def _build_player_observation(self, player_id: int) -> Dict[str, Any]:
        enemy_id = 1 - player_id
        player = self.state.players[player_id]
        enemy = self.state.players[enemy_id]

        own_tower_hp = [
            self._entity_hp_norm(tower_id) for tower_id in self.state.players[player_id].tower_ids
        ]
        enemy_tower_hp = [
            self._entity_hp_norm(tower_id) for tower_id in self.state.players[enemy_id].tower_ids
        ]
        own_base_hp = self._entity_hp_norm(self.state.players[player_id].base_id)
        enemy_base_hp = self._entity_hp_norm(self.state.players[enemy_id].base_id)

        card_count = max(1, len(self._card_id_to_idx) - 1)
        hand_ids = [
            self._card_id_to_idx.get(card.card_id, 0) / card_count for card in player.hand.cards
        ]
        preview_ids = [
            self._card_id_to_idx.get(card.card_id, 0) / card_count for card in player.hand.preview
        ]
        hand_levels = [card.level / self.config.card_level_max for card in player.hand.cards]
        cooldowns = [0.0 for _ in player.hand.cards]

        lane_unit_features: List[float] = []
        structured_units: List[Dict[str, Any]] = []
        for lane in (0, 1):
            lane_entities = self._lane_entities(lane)
            lane_entities = sorted(
                lane_entities,
                key=lambda entity: (abs(entity.x - self.config.river_x), entity.entity_id),
            )
            lane_entities = lane_entities[: self.config.obs_max_units_per_lane]
            for entity in lane_entities:
                fx = self._x_norm_for_player(entity.x, player_id)
                fy = (entity.y + self.config.arena_half_width) / (2 * self.config.arena_half_width)
                team_rel = 1.0 if entity.team == player_id else -1.0
                card_idx = self._card_id_to_idx.get(entity.template_id, 0) / card_count
                hp_norm = entity.hp / max(1.0, entity.max_hp)
                lane_unit_features.extend(
                    [
                        team_rel,
                        card_idx,
                        fx,
                        fy,
                        hp_norm,
                        1.0 if entity.is_flying else 0.0,
                        1.0 if entity.is_building else 0.0,
                    ]
                )
                structured_units.append(
                    {
                        "id": entity.entity_id,
                        "team": entity.team,
                        "template_id": entity.template_id,
                        "x": fx,
                        "y": fy,
                        "hp_norm": hp_norm,
                        "lane": lane,
                    }
                )

            missing = self.config.obs_max_units_per_lane - len(lane_entities)
            if missing > 0:
                lane_unit_features.extend([0.0] * (missing * self.config.obs_unit_features))

        vector: List[float] = [
            player.energy / self.config.max_energy,
            enemy.energy / self.config.max_energy,
            *own_tower_hp,
            own_base_hp,
            *enemy_tower_hp,
            enemy_base_hp,
            *hand_ids,
            *preview_ids,
            *hand_levels,
            *cooldowns,
            *lane_unit_features,
        ]

        return {
            "vector": vector,
            "structured": {
                "energy": {"self": player.energy, "enemy": enemy.energy},
                "hand": [card.card_id for card in player.hand.cards],
                "preview": [card.card_id for card in player.hand.preview],
                "tower_hp_norm": {"self": own_tower_hp, "enemy": enemy_tower_hp},
                "base_hp_norm": {"self": own_base_hp, "enemy": enemy_base_hp},
                "units": structured_units,
            },
        }

    def _entity_hp_norm(self, entity_id: int) -> float:
        entity = self.state.entities.get(entity_id)
        if entity is None:
            return 0.0
        return entity.hp / max(1.0, entity.max_hp)

    def _lane_entities(self, lane: int) -> List[Entity]:
        return [
            entity
            for entity in self.state.entities.values()
            if entity.alive
            and entity.lane == lane
            and not isinstance(entity, (Projectile, SpellEffect))
        ]

    def _x_norm_for_player(self, x_value: float, player_id: int) -> float:
        if player_id == 0:
            return x_value / self.config.arena_length
        return (self.config.arena_length - x_value) / self.config.arena_length

    def _render_rgb_array(self) -> Any:
        width = 640
        height = 260
        try:
            import numpy as np
        except ImportError:
            return [[[0, 0, 0] for _ in range(width)] for _ in range(height)]

        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, :] = (30, 45, 35)

        lane_top = int(height * 0.25)
        lane_bottom = int(height * 0.75)
        frame[lane_top - 1 : lane_top + 1, :, :] = (80, 120, 80)
        frame[lane_bottom - 1 : lane_bottom + 1, :, :] = (80, 120, 80)
        river_x = int((self.config.river_x / self.config.arena_length) * width)
        frame[:, river_x - 1 : river_x + 1, :] = (70, 120, 160)

        for entity in self.state.entities.values():
            if not entity.alive or isinstance(entity, (Projectile, SpellEffect)):
                continue
            px = int((entity.x / self.config.arena_length) * (width - 1))
            py = int(
                ((self.config.arena_half_width - entity.y) / (2 * self.config.arena_half_width))
                * (height - 1)
            )
            color = (70, 180, 240) if entity.team == 0 else (240, 100, 70)
            if entity.is_building:
                color = (220, 220, 140) if entity.team == 0 else (220, 160, 80)
            r = max(2, int(entity.radius * 6))
            y0 = max(0, py - r)
            y1 = min(height, py + r + 1)
            x0 = max(0, px - r)
            x1 = min(width, px + r + 1)
            frame[y0:y1, x0:x1, :] = color
        return frame
