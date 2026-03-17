from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import random
import time
from typing import Deque, Dict, List, Optional, Tuple

from .actions import PlayCardAction
from .agents import HeuristicAgent
from .engine import GameEngine
from .entities import Base, Entity, Projectile, SpellEffect, Tower, Unit
from .game_config import GameConfig

try:
    import pygame
except ImportError:  # pragma: no cover
    pygame = None

Color = Tuple[int, int, int]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * _clamp(t, 0.0, 1.0)


def _lerp_color(left: Color, right: Color, t: float) -> Color:
    return (
        int(_lerp(left[0], right[0], t)),
        int(_lerp(left[1], right[1], t)),
        int(_lerp(left[2], right[2], t)),
    )


def _stable_hash(text: str) -> int:
    h = 2166136261
    for char in text.encode("utf-8"):
        h ^= char
        h = (h * 16777619) & 0xFFFFFFFF
    return h


@dataclass(frozen=True)
class Layout:
    hud_rect: "pygame.Rect"
    field_rect: "pygame.Rect"
    hand_rect: "pygame.Rect"


@dataclass
class Particle:
    x_px: float
    y_px: float
    vx_px: float
    vy_px: float
    radius_px: float
    life_s: float
    max_life_s: float
    color: Color

    @property
    def alive(self) -> bool:
        return self.life_s > 0

    def step(self, dt: float) -> None:
        self.x_px += self.vx_px * dt
        self.y_px += self.vy_px * dt
        self.vy_px += 220.0 * dt
        self.life_s -= dt


class AssetStore:
    def __init__(self, asset_dir: Path) -> None:
        self.asset_dir = asset_dir
        self.asset_dir.mkdir(parents=True, exist_ok=True)
        self._cache: Dict[Tuple[str, int, int], Optional["pygame.Surface"]] = {}

    def get_card_icon(self, card_id: str, size: Tuple[int, int]) -> Optional["pygame.Surface"]:
        candidates = [f"card_{card_id}", card_id, "card_default"]
        return self._load_candidates(candidates, size)

    def get_world_sprite(
        self, entity: Entity, size: Tuple[int, int]
    ) -> Optional["pygame.Surface"]:
        if isinstance(entity, Base):
            names = [f"base_{entity.team}", "base"]
        elif isinstance(entity, Tower):
            names = [f"tower_{entity.team}", "tower"]
        elif entity.is_building:
            names = [
                f"building_{entity.template_id}",
                f"entity_{entity.template_id}",
                "building_default",
                "entity_default",
            ]
        else:
            names = [
                f"unit_{entity.template_id}",
                f"entity_{entity.template_id}",
                "unit_default",
                "entity_default",
            ]
        return self._load_candidates(names, size)

    def _load_candidates(
        self, names: List[str], size: Tuple[int, int]
    ) -> Optional["pygame.Surface"]:
        for name in names:
            maybe = self._load_sprite(name, size)
            if maybe is not None:
                return maybe
        return None

    def _load_sprite(self, name: str, size: Tuple[int, int]) -> Optional["pygame.Surface"]:
        key = (name, size[0], size[1])
        if key in self._cache:
            return self._cache[key]

        path = self.asset_dir / f"{name}.png"
        if not path.exists():
            self._cache[key] = None
            return None

        try:
            loaded = pygame.image.load(str(path)).convert_alpha()
            scaled = pygame.transform.smoothscale(loaded, size)
            self._cache[key] = scaled
            return scaled
        except pygame.error:
            self._cache[key] = None
            return None


class LocalClient:
    def __init__(self, seed: int = 0) -> None:
        self.config = GameConfig()
        self.engine = GameEngine(config=self.config, seed=seed)
        self.ai = HeuristicAgent()
        self.selected_card = 0
        self.pending_action: Optional[PlayCardAction] = None
        self.paused = False
        self.slow_mo = False
        self.debug_overlay = False
        self.visual_time = 0.0
        self.random = random.Random(seed + 991)

        self.assets: Optional[AssetStore] = None
        self.font_small: Optional["pygame.font.Font"] = None
        self.font_body: Optional["pygame.font.Font"] = None
        self.font_title: Optional["pygame.font.Font"] = None

        self.hand_card_rects: List["pygame.Rect"] = []
        self.preview_rect: Optional["pygame.Rect"] = None
        self._background_cache: Dict[Tuple[int, int], "pygame.Surface"] = {}

        self.particles: List[Particle] = []
        self.projectile_trails: Dict[int, Deque[Tuple[int, int]]] = {}

    def run(self) -> None:
        if pygame is None:
            raise ImportError("pygame is required to run play.py. Install with `pip install pygame`.")

        pygame.init()
        screen = pygame.display.set_mode((1280, 760), pygame.RESIZABLE)
        pygame.display.set_caption("Royale-Like Battle Arena")
        clock = pygame.time.Clock()

        self.font_small = pygame.font.SysFont("segoeui", 15)
        self.font_body = pygame.font.SysFont("segoeuisemibold", 20)
        self.font_title = pygame.font.SysFont("segoeuiblack", 32)

        asset_dir = Path(__file__).resolve().parent.parent / "assets" / "sprites"
        self.assets = AssetStore(asset_dir=asset_dir)

        running = True
        accumulator = 0.0
        last_time = time.perf_counter()

        while running:
            now = time.perf_counter()
            frame_dt = min(0.1, now - last_time)
            last_time = now
            accumulator += frame_dt
            self.visual_time += frame_dt

            layout = self._build_layout(screen.get_rect())

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    w = max(980, event.w)
                    h = max(620, event.h)
                    screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
                    layout = self._build_layout(screen.get_rect())
                elif event.type == pygame.KEYDOWN:
                    running = self._handle_keydown(event.key, running)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos, layout)

            sim_dt = self.config.tick_dt * (2.0 if self.slow_mo else 1.0)
            while not self.paused and accumulator >= sim_dt:
                accumulator -= sim_dt
                before = self._capture_entity_snapshot()
                human_action = self.pending_action or PlayCardAction.noop()
                ai_action = self.ai.act(self.engine, player_id=1)
                _, _, done, _ = self.engine.step(human_action, ai_action)
                self.pending_action = None
                self._emit_destruction_particles(before, layout.field_rect)
                if done:
                    self.paused = True
                    break

            self._update_particles(frame_dt)
            self._draw(screen, layout)
            pygame.display.flip()
            clock.tick(60)

        pygame.quit()

    def _handle_keydown(self, key: int, running: bool) -> bool:
        if key == pygame.K_ESCAPE:
            return False
        if key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
            self.selected_card = key - pygame.K_1
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_s:
            self.slow_mo = not self.slow_mo
        elif key == pygame.K_d:
            self.debug_overlay = not self.debug_overlay
        elif key == pygame.K_r:
            self.engine.reset()
            self.paused = False
            self.pending_action = None
            self.particles.clear()
            self.projectile_trails.clear()
        return running

    def _handle_click(self, pos: Tuple[int, int], layout: Layout) -> None:
        px, py = pos

        for index, rect in enumerate(self.hand_card_rects):
            if rect.collidepoint(px, py):
                self.selected_card = index
                return

        if layout.field_rect.collidepoint(px, py):
            self.pending_action = self._action_from_field_click(pos, layout.field_rect)

    def _action_from_field_click(
        self, pos: Tuple[int, int], field_rect: "pygame.Rect"
    ) -> PlayCardAction:
        px, py = pos
        lane = 0 if py < field_rect.centery else 1

        world_x = self._screen_to_world_x(px, field_rect)
        start = self.config.spawn_margin
        end = self.config.river_x - self.config.spawn_margin
        world_x = _clamp(world_x, start, end)
        ratio = (world_x - start) / max(1e-6, end - start)
        x_bucket = int(round(ratio * (self.config.x_buckets - 1)))

        return PlayCardAction(card_index=self.selected_card, lane=lane, x_bucket=x_bucket)

    def _build_layout(self, screen_rect: "pygame.Rect") -> Layout:
        margin = max(12, int(min(screen_rect.width, screen_rect.height) * 0.015))
        hud_h = max(84, int(screen_rect.height * 0.13))
        hand_h = max(152, int(screen_rect.height * 0.22))

        hud_rect = pygame.Rect(
            margin,
            margin,
            screen_rect.width - 2 * margin,
            hud_h,
        )
        field_top = hud_rect.bottom + margin
        field_h = max(220, screen_rect.height - hud_h - hand_h - margin * 4)
        field_rect = pygame.Rect(
            margin,
            field_top,
            screen_rect.width - 2 * margin,
            field_h,
        )
        hand_rect = pygame.Rect(
            margin,
            field_rect.bottom + margin,
            screen_rect.width - 2 * margin,
            max(120, screen_rect.bottom - (field_rect.bottom + margin * 2)),
        )
        return Layout(hud_rect=hud_rect, field_rect=field_rect, hand_rect=hand_rect)

    def _capture_entity_snapshot(self) -> Dict[int, Tuple[float, float, int, str]]:
        snapshot: Dict[int, Tuple[float, float, int, str]] = {}
        for entity in self.engine.state.entities.values():
            if not entity.alive:
                continue
            if isinstance(entity, (Projectile, SpellEffect)):
                continue
            snapshot[entity.entity_id] = (entity.x, entity.y, entity.team, entity.kind)
        return snapshot

    def _emit_destruction_particles(
        self,
        before_snapshot: Dict[int, Tuple[float, float, int, str]],
        field_rect: "pygame.Rect",
    ) -> None:
        alive_ids = set(self.engine.state.entities.keys())
        for entity_id, (x, y, team, kind) in before_snapshot.items():
            if entity_id in alive_ids:
                continue
            sx, sy = self._world_to_screen(x, y, field_rect)
            count = 10 if kind == "unit" else 16
            self._spawn_particle_burst(sx, sy, team, count)

    def _spawn_particle_burst(self, x_px: int, y_px: int, team: int, count: int) -> None:
        core, accent = self._team_palette(team)
        for _ in range(count):
            angle = self.random.uniform(0.0, math.tau)
            speed = self.random.uniform(50.0, 180.0)
            radius = self.random.uniform(1.5, 4.2)
            color = core if self.random.random() < 0.7 else accent
            self.particles.append(
                Particle(
                    x_px=float(x_px),
                    y_px=float(y_px),
                    vx_px=math.cos(angle) * speed,
                    vy_px=math.sin(angle) * speed - 60.0,
                    radius_px=radius,
                    life_s=self.random.uniform(0.3, 0.8),
                    max_life_s=0.8,
                    color=color,
                )
            )

    def _update_particles(self, dt: float) -> None:
        for particle in self.particles:
            particle.step(dt)
        self.particles = [particle for particle in self.particles if particle.alive]
    def _draw(self, screen: "pygame.Surface", layout: Layout) -> None:
        bg = self._get_background(screen.get_size())
        screen.blit(bg, (0, 0))

        self._draw_arena(screen, layout.field_rect)
        self._draw_entities(screen, layout.field_rect)
        self._draw_projectiles(screen, layout.field_rect)
        self._draw_spells(screen, layout.field_rect)
        self._draw_particles(screen)
        self._draw_hud(screen, layout.hud_rect)
        self._draw_hand_panel(screen, layout.hand_rect)
        self._draw_end_banner(screen, layout.hud_rect)

    def _get_background(self, size: Tuple[int, int]) -> "pygame.Surface":
        cached = self._background_cache.get(size)
        if cached is not None:
            return cached

        width, height = size
        surface = pygame.Surface(size)
        top = (8, 14, 28)
        bottom = (16, 38, 66)
        for y in range(height):
            t = y / max(1, height - 1)
            color = _lerp_color(top, bottom, t)
            pygame.draw.line(surface, color, (0, y), (width, y))

        glow = pygame.Surface(size, pygame.SRCALPHA)
        pygame.draw.ellipse(
            glow,
            (30, 110, 180, 60),
            pygame.Rect(int(width * 0.08), int(height * -0.18), int(width * 0.9), int(height * 0.7)),
        )
        pygame.draw.ellipse(
            glow,
            (180, 120, 40, 45),
            pygame.Rect(int(width * -0.1), int(height * 0.5), int(width * 0.65), int(height * 0.5)),
        )
        surface.blit(glow, (0, 0))

        self._background_cache[size] = surface
        return surface

    def _draw_arena(self, screen: "pygame.Surface", field_rect: "pygame.Rect") -> None:
        arena = pygame.Surface(field_rect.size, pygame.SRCALPHA)
        outer = arena.get_rect()

        pygame.draw.rect(arena, (25, 78, 58), outer, border_radius=18)
        pygame.draw.rect(arena, (64, 154, 114), outer, width=3, border_radius=18)

        band_h = max(46, int(field_rect.height * 0.2))
        for lane in (0, 1):
            y_px = self._world_to_screen(self.config.river_x, self.config.lane_index_to_y(lane), field_rect)[1]
            y_local = y_px - field_rect.top
            band = pygame.Rect(16, y_local - band_h // 2, field_rect.width - 32, band_h)
            pygame.draw.rect(arena, (47, 128, 94, 140), band, border_radius=12)

        for col in range(1, 12):
            x = int(col * field_rect.width / 12)
            pygame.draw.line(arena, (54, 130, 96, 90), (x, 12), (x, field_rect.height - 12), 1)

        river_x_world = self.config.river_x
        river_x_px = self._world_to_screen(river_x_world, 0.0, field_rect)[0]
        river_local_x = river_x_px - field_rect.left
        river_rect = pygame.Rect(river_local_x - 18, 8, 36, field_rect.height - 16)
        pygame.draw.rect(arena, (20, 94, 134, 220), river_rect, border_radius=10)
        pygame.draw.rect(arena, (110, 190, 225, 180), river_rect, width=2, border_radius=10)

        stripe_surface = pygame.Surface((river_rect.width, river_rect.height), pygame.SRCALPHA)
        for i in range(0, stripe_surface.get_height(), 16):
            drift = int(6 * math.sin(self.visual_time * 2.4 + i * 0.07))
            pygame.draw.line(
                stripe_surface,
                (165, 235, 255, 80),
                (2 + drift, i),
                (stripe_surface.get_width() - 2 + drift, i - 5),
                2,
            )
        arena.blit(stripe_surface, river_rect.topleft)

        for lane_y in self.config.lane_y:
            y_px = self._world_to_screen(river_x_world, lane_y, field_rect)[1] - field_rect.top
            bridge = pygame.Rect(river_local_x - 44, y_px - 13, 88, 26)
            pygame.draw.rect(arena, (170, 136, 82, 230), bridge, border_radius=7)
            pygame.draw.rect(arena, (230, 200, 140, 220), bridge, width=2, border_radius=7)

        if self.pending_action is not None:
            marker_x = self.config.x_bucket_to_pos(0, self.pending_action.x_bucket)
            marker_y = self.config.lane_index_to_y(self.pending_action.lane)
            sx, sy = self._world_to_screen(marker_x, marker_y, field_rect)
            sx -= field_rect.left
            sy -= field_rect.top
            radius = 18 + int(3 * math.sin(self.visual_time * 7.0))
            pygame.draw.circle(arena, (255, 252, 220, 200), (sx, sy), radius, 2)

        screen.blit(arena, field_rect.topleft)

    def _draw_entities(self, screen: "pygame.Surface", field_rect: "pygame.Rect") -> None:
        entities = [
            entity
            for entity in self.engine.state.entities.values()
            if entity.alive and not isinstance(entity, (Projectile, SpellEffect))
        ]
        entities.sort(
            key=lambda entity: (
                0 if isinstance(entity, (Base, Tower)) or entity.is_building else 1,
                self._world_to_screen(entity.x, entity.y, field_rect)[1],
                entity.entity_id,
            )
        )

        for entity in entities:
            if isinstance(entity, (Base, Tower)):
                self._draw_structure(screen, entity, field_rect)
            elif isinstance(entity, Unit):
                self._draw_unit(screen, entity, field_rect)

    def _draw_structure(
        self, screen: "pygame.Surface", entity: Entity, field_rect: "pygame.Rect"
    ) -> None:
        x, y = self._world_to_screen(entity.x, entity.y, field_rect)
        scale = (field_rect.width / self.config.arena_length) * (0.65 if isinstance(entity, Base) else 0.48)
        radius = max(12, int(entity.radius * scale))

        sprite = None
        if self.assets is not None:
            sprite = self.assets.get_world_sprite(entity, (radius * 3, radius * 3))
        if sprite is not None:
            rect = sprite.get_rect(center=(x, y))
            screen.blit(sprite, rect)
        else:
            core, accent = self._team_palette(entity.team)
            dark = _lerp_color(core, (18, 22, 26), 0.55)
            if isinstance(entity, Base):
                base_rect = pygame.Rect(x - radius - 12, y - radius - 9, 2 * radius + 24, 2 * radius + 18)
                pygame.draw.rect(screen, dark, base_rect.inflate(6, 6), border_radius=8)
                pygame.draw.rect(screen, core, base_rect, border_radius=8)
                roof = [(x, y - radius - 16), (x - radius - 6, y - radius + 4), (x + radius + 6, y - radius + 4)]
                pygame.draw.polygon(screen, accent, roof)
            else:
                tower_rect = pygame.Rect(x - radius - 6, y - radius - 10, 2 * radius + 12, 2 * radius + 20)
                pygame.draw.rect(screen, dark, tower_rect.inflate(4, 4), border_radius=6)
                pygame.draw.rect(screen, core, tower_rect, border_radius=6)
                cap = pygame.Rect(x - radius - 10, y - radius - 16, 2 * radius + 20, 8)
                pygame.draw.rect(screen, accent, cap, border_radius=4)

        ratio = entity.hp / max(1.0, entity.max_hp)
        self._draw_health_bar(screen, x, y - radius - 22, max(34, radius * 2), ratio, entity.team)

        if self.debug_overlay:
            self._draw_range_ring(screen, x, y, getattr(entity, "attack_range", 0.0), field_rect, (220, 220, 220))

    def _draw_unit(self, screen: "pygame.Surface", entity: Unit, field_rect: "pygame.Rect") -> None:
        x, y = self._world_to_screen(entity.x, entity.y, field_rect)
        bob = 0.0 if entity.is_building else math.sin(self.visual_time * 5.2 + entity.entity_id * 0.21) * 2.2
        y = int(y + bob)
        scale = (field_rect.width / self.config.arena_length) * 0.46
        radius = max(6, int(entity.radius * scale))

        shadow_rect = pygame.Rect(x - radius, y + radius - 2, radius * 2, max(4, radius // 2))
        pygame.draw.ellipse(screen, (10, 16, 20, 90), shadow_rect)

        sprite = None
        if self.assets is not None:
            sprite = self.assets.get_world_sprite(entity, (radius * 3, radius * 3))
        if sprite is not None:
            screen.blit(sprite, sprite.get_rect(center=(x, y)))
        else:
            base, accent = self._entity_palette(entity.template_id, entity.team)
            if entity.is_building:
                points = []
                for i in range(6):
                    angle = math.tau * (i / 6.0) + 0.2
                    px = x + int(math.cos(angle) * radius * 1.2)
                    py = y + int(math.sin(angle) * radius * 1.2)
                    points.append((px, py))
                pygame.draw.polygon(screen, _lerp_color(base, (20, 20, 20), 0.45), points, 0)
                pygame.draw.polygon(screen, base, points, 2)
            elif entity.is_flying:
                wing = int(radius * 1.6 + 1.2 * math.sin(self.visual_time * 8.0 + entity.entity_id))
                body = [(x, y - radius), (x + wing, y), (x, y + radius), (x - wing, y)]
                pygame.draw.polygon(screen, base, body)
                pygame.draw.circle(screen, accent, (x, y), max(3, radius // 3))
            else:
                pygame.draw.circle(screen, base, (x, y), radius)
                pygame.draw.circle(screen, accent, (x - radius // 3, y - radius // 3), max(3, radius // 3))
                pygame.draw.circle(screen, _lerp_color(base, (0, 0, 0), 0.55), (x, y), radius, 2)

        self._draw_unit_auras(screen, entity, x, y, radius, field_rect)
        ratio = entity.hp / max(1.0, entity.max_hp)
        self._draw_health_bar(screen, x, y - radius - 12, max(24, radius * 2), ratio, entity.team)

        if self.debug_overlay:
            self._draw_range_ring(
                screen,
                x,
                y,
                entity.attack_range,
                field_rect,
                (200, 220, 255) if entity.team == 0 else (255, 210, 190),
            )
            label = self.font_small.render(entity.template_id, True, (234, 234, 234))
            screen.blit(label, (x - label.get_width() // 2, y + radius + 10))
    def _draw_unit_auras(
        self,
        screen: "pygame.Surface",
        entity: Unit,
        x: int,
        y: int,
        radius: int,
        field_rect: "pygame.Rect",
    ) -> None:
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        now = self.engine.state.time_s

        if entity.heal_per_second > 0 or entity.heal_pulse > 0:
            r = radius + int(3 + 2 * math.sin(self.visual_time * 5.0))
            pygame.draw.circle(overlay, (86, 235, 154, 120), (x, y), r, 2)
        if entity.taunt_radius > 0:
            aura_radius = int(entity.taunt_radius * (field_rect.width / self.config.arena_length))
            pygame.draw.circle(overlay, (255, 176, 76, 45), (x, y), aura_radius, 2)
        if entity.invis_until > now:
            pulse = int(50 + 40 * math.sin(self.visual_time * 9.0 + entity.entity_id))
            pygame.draw.circle(overlay, (190, 190, 255, pulse), (x, y), radius + 4, 2)
        if entity.stun_until > now:
            pygame.draw.circle(overlay, (255, 235, 120, 180), (x, y), radius + 6, 2)

        screen.blit(overlay, (0, 0))

    def _draw_projectiles(self, screen: "pygame.Surface", field_rect: "pygame.Rect") -> None:
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        active_ids = set()

        projectiles = [
            entity for entity in self.engine.state.entities.values() if isinstance(entity, Projectile) and entity.alive
        ]
        for projectile in projectiles:
            x, y = self._world_to_screen(projectile.x, projectile.y, field_rect)
            active_ids.add(projectile.entity_id)

            trail = self.projectile_trails.setdefault(projectile.entity_id, deque(maxlen=7))
            trail.append((x, y))

            points = list(trail)
            for idx in range(len(points) - 1):
                t = idx / max(1, len(points) - 1)
                color = (255, 244, 170, int(40 + 170 * t))
                width = max(1, int(1 + 2 * t))
                pygame.draw.line(overlay, color, points[idx], points[idx + 1], width)

            pygame.draw.circle(overlay, (255, 250, 225, 240), (x, y), 4)
            pygame.draw.circle(overlay, (255, 188, 100, 180), (x, y), 7, 1)

        for projectile_id in list(self.projectile_trails.keys()):
            if projectile_id not in active_ids:
                del self.projectile_trails[projectile_id]

        screen.blit(overlay, (0, 0))

    def _draw_spells(self, screen: "pygame.Surface", field_rect: "pygame.Rect") -> None:
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        for entity in self.engine.state.entities.values():
            if not isinstance(entity, SpellEffect) or not entity.alive:
                continue

            x, y = self._world_to_screen(entity.x, entity.y, field_rect)
            radius = int(entity.radius_effect * (field_rect.width / self.config.arena_length))
            template = self.config.card_templates.get(entity.template_id)
            cast_time = template.cast_time if template is not None and template.cast_time > 0 else 0.6
            progress = 1.0 - _clamp(entity.cast_time_remaining / cast_time, 0.0, 1.0)
            pulse = int(120 + 100 * math.sin(self.visual_time * 11.0 + entity.entity_id))
            color = (255, int(170 + 70 * progress), 88, pulse)
            pygame.draw.circle(overlay, color, (x, y), max(8, radius), 2)
            inner = max(4, int(radius * progress))
            pygame.draw.circle(overlay, (255, 120, 66, 60), (x, y), inner)
        screen.blit(overlay, (0, 0))

    def _draw_particles(self, screen: "pygame.Surface") -> None:
        if not self.particles:
            return
        layer = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        for particle in self.particles:
            t = _clamp(particle.life_s / max(0.0001, particle.max_life_s), 0.0, 1.0)
            alpha = int(255 * t)
            radius = max(1, int(particle.radius_px * (0.4 + 0.8 * t)))
            pygame.draw.circle(
                layer,
                (particle.color[0], particle.color[1], particle.color[2], alpha),
                (int(particle.x_px), int(particle.y_px)),
                radius,
            )
        screen.blit(layer, (0, 0))

    def _draw_hud(self, screen: "pygame.Surface", hud_rect: "pygame.Rect") -> None:
        panel = pygame.Surface(hud_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (12, 24, 34, 210), panel.get_rect(), border_radius=12)
        pygame.draw.rect(panel, (77, 133, 171, 220), panel.get_rect(), width=2, border_radius=12)
        screen.blit(panel, hud_rect.topleft)

        p0 = self.engine.state.players[0]
        p1 = self.engine.state.players[1]
        base0 = self.engine.state.entities.get(p0.base_id)
        base1 = self.engine.state.entities.get(p1.base_id)
        ratio0 = 0.0 if base0 is None else base0.hp / max(1.0, base0.max_hp)
        ratio1 = 0.0 if base1 is None else base1.hp / max(1.0, base1.max_hp)

        left_col = pygame.Rect(hud_rect.left + 16, hud_rect.top + 14, hud_rect.width // 3, hud_rect.height - 28)
        right_col = pygame.Rect(hud_rect.right - hud_rect.width // 3 - 16, hud_rect.top + 14, hud_rect.width // 3, hud_rect.height - 28)
        mid_col = pygame.Rect(left_col.right + 20, hud_rect.top + 10, hud_rect.width - left_col.width - right_col.width - 72, hud_rect.height - 20)

        self._draw_player_status(screen, left_col, "Player", 0, p0.energy, ratio0, align_left=True)
        self._draw_player_status(screen, right_col, "AI", 1, p1.energy, ratio1, align_left=False)

        remaining = max(0.0, self.config.max_match_time_s - self.engine.state.time_s)
        mins = int(remaining // 60)
        secs = int(remaining % 60)
        timer = f"{mins:01d}:{secs:02d}"
        timer_text = self.font_title.render(timer, True, (248, 243, 220))
        timer_x = mid_col.centerx - timer_text.get_width() // 2
        timer_y = mid_col.top + 2
        screen.blit(timer_text, (timer_x, timer_y))

        mode = "PAUSED" if self.paused else "LIVE"
        mode_color = (255, 212, 120) if self.paused else (120, 245, 170)
        mode_text = self.font_body.render(
            f"{mode}  |  SlowMo={'ON' if self.slow_mo else 'OFF'}  |  Debug={'ON' if self.debug_overlay else 'OFF'}",
            True,
            mode_color,
        )
        screen.blit(
            mode_text,
            (mid_col.centerx - mode_text.get_width() // 2, mid_col.bottom - mode_text.get_height() - 4),
        )

    def _draw_player_status(
        self,
        screen: "pygame.Surface",
        rect: "pygame.Rect",
        label: str,
        team: int,
        energy: float,
        base_ratio: float,
        *,
        align_left: bool,
    ) -> None:
        core, accent = self._team_palette(team)
        title = self.font_body.render(label, True, core)
        title_x = rect.left if align_left else rect.right - title.get_width()
        screen.blit(title, (title_x, rect.top))

        bar_w = min(220, rect.width)
        bar_h = 14
        bar_x = rect.left if align_left else rect.right - bar_w
        bar_y = rect.top + 28
        self._draw_meter(screen, pygame.Rect(bar_x, bar_y, bar_w, bar_h), base_ratio, core, accent, "Base HP")

        energy_rect = pygame.Rect(bar_x, bar_y + 24, bar_w, 12)
        self._draw_energy_meter(screen, energy_rect, energy, team)

    def _draw_meter(
        self,
        screen: "pygame.Surface",
        rect: "pygame.Rect",
        ratio: float,
        core: Color,
        accent: Color,
        caption: str,
    ) -> None:
        pygame.draw.rect(screen, (10, 18, 24), rect, border_radius=4)
        fill = rect.copy()
        fill.width = int(rect.width * _clamp(ratio, 0.0, 1.0))
        if fill.width > 0:
            pygame.draw.rect(screen, _lerp_color(core, accent, 0.35), fill, border_radius=4)
        pygame.draw.rect(screen, (200, 220, 230), rect, width=1, border_radius=4)
        text = self.font_small.render(caption, True, (218, 223, 226))
        screen.blit(text, (rect.left, rect.top - text.get_height() - 1))

    def _draw_energy_meter(
        self, screen: "pygame.Surface", rect: "pygame.Rect", energy: float, team: int
    ) -> None:
        core, accent = self._team_palette(team)
        segments = int(self.config.max_energy)
        pad = 2
        seg_w = max(2, (rect.width - pad * (segments - 1)) // segments)
        current = int(math.floor(energy + 1e-9))
        frac = energy - current
        for i in range(segments):
            seg = pygame.Rect(rect.left + i * (seg_w + pad), rect.top, seg_w, rect.height)
            if i < current:
                color = _lerp_color(core, accent, 0.25)
            elif i == current and frac > 0:
                color = _lerp_color((32, 40, 48), core, frac)
            else:
                color = (28, 33, 40)
            pygame.draw.rect(screen, color, seg, border_radius=2)
        pygame.draw.rect(screen, (175, 192, 202), rect, width=1, border_radius=3)
    def _draw_hand_panel(self, screen: "pygame.Surface", hand_rect: "pygame.Rect") -> None:
        panel = pygame.Surface(hand_rect.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, (16, 20, 29, 220), panel.get_rect(), border_radius=12)
        pygame.draw.rect(panel, (118, 126, 169, 220), panel.get_rect(), width=2, border_radius=12)
        screen.blit(panel, hand_rect.topleft)

        p0 = self.engine.state.players[0]
        preview_card = p0.hand.preview[0] if p0.hand.preview else None

        gap = 12
        preview_w = min(182, max(130, int(hand_rect.width * 0.18)))
        cards_area_w = max(360, hand_rect.width - preview_w - gap * 7)
        card_w = max(92, int((cards_area_w - gap * 3) / 4))
        card_h = max(92, hand_rect.height - 24)
        start_x = hand_rect.left + gap
        y = hand_rect.top + 12

        self.hand_card_rects = []
        for index, card in enumerate(p0.hand.cards):
            x = start_x + index * (card_w + gap)
            card_rect = pygame.Rect(x, y, card_w, card_h)
            self.hand_card_rects.append(card_rect)
            self._draw_single_card(screen, card_rect, card.card_id, card.level, index, p0.energy)

        preview_x = hand_rect.right - preview_w - gap
        preview_rect = pygame.Rect(preview_x, y, preview_w, card_h)
        self.preview_rect = preview_rect
        self._draw_preview_card(screen, preview_rect, preview_card.card_id if preview_card else "none")

        help_text = self.font_small.render(
            "Controls: 1-4 select card | Click arena to deploy | Space pause | S slow-mo | D debug | R reset | Esc quit",
            True,
            (210, 216, 230),
        )
        screen.blit(help_text, (hand_rect.left + 12, hand_rect.bottom - help_text.get_height() - 6))

    def _draw_single_card(
        self,
        screen: "pygame.Surface",
        rect: "pygame.Rect",
        card_id: str,
        level: int,
        index: int,
        energy_available: float,
    ) -> None:
        template = self.config.card_templates.get(card_id)
        cost = 0 if template is None else template.cost
        can_play = energy_available + 1e-9 >= cost
        selected = index == self.selected_card

        base_color, accent = self._entity_palette(card_id, team=0)
        border = (255, 232, 126) if selected else (130, 145, 168)
        body = _lerp_color(base_color, (22, 25, 31), 0.62 if can_play else 0.78)
        pygame.draw.rect(screen, body, rect, border_radius=10)
        pygame.draw.rect(screen, border, rect, width=2 if selected else 1, border_radius=10)

        icon_rect = pygame.Rect(rect.left + 8, rect.top + 8, rect.width - 16, int(rect.height * 0.54))
        icon = self.assets.get_card_icon(card_id, icon_rect.size) if self.assets is not None else None
        if icon is not None:
            screen.blit(icon, icon_rect.topleft)
        else:
            self._draw_procedural_card_icon(screen, icon_rect, card_id, base_color, accent)

        name = card_id.replace("_", " ").title()
        if template is not None:
            name = template.display_name
        name_text = self.font_small.render(name, True, (235, 238, 242))
        screen.blit(name_text, (rect.left + 8, icon_rect.bottom + 4))

        meta = self.font_small.render(f"Lv{level}", True, (194, 207, 226))
        screen.blit(meta, (rect.left + 8, rect.bottom - meta.get_height() - 8))

        key = self.font_small.render(str(index + 1), True, (240, 248, 255))
        key_bg = pygame.Rect(rect.left + 7, rect.top + 6, 18, 18)
        pygame.draw.rect(screen, (20, 28, 38), key_bg, border_radius=4)
        pygame.draw.rect(screen, (132, 156, 176), key_bg, width=1, border_radius=4)
        screen.blit(key, (key_bg.centerx - key.get_width() // 2, key_bg.centery - key.get_height() // 2))

        cost_r = 13
        cost_center = (rect.right - cost_r - 8, rect.top + cost_r + 8)
        pygame.draw.circle(screen, (47, 77, 129), cost_center, cost_r)
        pygame.draw.circle(screen, (165, 198, 255), cost_center, cost_r, 2)
        cost_text = self.font_small.render(str(cost), True, (248, 252, 255))
        screen.blit(cost_text, (cost_center[0] - cost_text.get_width() // 2, cost_center[1] - cost_text.get_height() // 2))

        if not can_play:
            shade = pygame.Surface(rect.size, pygame.SRCALPHA)
            shade.fill((8, 8, 14, 120))
            screen.blit(shade, rect.topleft)

    def _draw_preview_card(self, screen: "pygame.Surface", rect: "pygame.Rect", card_id: str) -> None:
        pygame.draw.rect(screen, (24, 28, 39), rect, border_radius=10)
        pygame.draw.rect(screen, (124, 136, 168), rect, width=1, border_radius=10)

        title = self.font_small.render("Next Card", True, (205, 214, 226))
        screen.blit(title, (rect.left + 10, rect.top + 8))

        icon_rect = pygame.Rect(rect.left + 10, rect.top + 30, rect.width - 20, rect.height - 60)
        base, accent = self._entity_palette(card_id, team=0)
        icon = self.assets.get_card_icon(card_id, icon_rect.size) if self.assets is not None else None
        if icon is not None:
            screen.blit(icon, icon_rect.topleft)
        else:
            self._draw_procedural_card_icon(screen, icon_rect, card_id, base, accent)

        name = card_id.replace("_", " ").title()
        template = self.config.card_templates.get(card_id)
        if template is not None:
            name = template.display_name
        label = self.font_small.render(name, True, (232, 236, 242))
        screen.blit(label, (rect.centerx - label.get_width() // 2, rect.bottom - label.get_height() - 8))

    def _draw_procedural_card_icon(
        self,
        screen: "pygame.Surface",
        rect: "pygame.Rect",
        card_id: str,
        base: Color,
        accent: Color,
    ) -> None:
        surface = pygame.Surface(rect.size, pygame.SRCALPHA)
        for y in range(surface.get_height()):
            t = y / max(1, surface.get_height() - 1)
            color = _lerp_color(_lerp_color(base, (12, 14, 18), 0.70), accent, t * 0.22)
            pygame.draw.line(surface, color, (0, y), (surface.get_width(), y))

        seed = _stable_hash(card_id)
        count = 4 + (seed % 4)
        for i in range(count):
            angle = (math.tau * (i / count)) + ((seed >> 3) % 100) / 100.0
            r = min(rect.width, rect.height) * (0.18 + (i % 3) * 0.08)
            cx = rect.width / 2 + math.cos(angle + self.visual_time * 0.3) * (rect.width * 0.18)
            cy = rect.height / 2 + math.sin(angle + self.visual_time * 0.3) * (rect.height * 0.18)
            pygame.draw.circle(surface, (*accent, 120), (int(cx), int(cy)), int(r), 1)

        glyph_rect = pygame.Rect(0, 0, int(rect.width * 0.45), int(rect.width * 0.45))
        glyph_rect.center = (rect.width // 2, rect.height // 2)
        pygame.draw.rect(surface, _lerp_color(base, accent, 0.45), glyph_rect, border_radius=8)
        pygame.draw.rect(surface, (240, 245, 255), glyph_rect, 2, border_radius=8)
        screen.blit(surface, rect.topleft)

    def _draw_end_banner(self, screen: "pygame.Surface", hud_rect: "pygame.Rect") -> None:
        if not self.engine.state.done:
            return
        text = "Draw"
        if self.engine.state.winner in (0, 1):
            text = "Victory" if self.engine.state.winner == 0 else "Defeat"
        color = (132, 248, 164) if text == "Victory" else (255, 176, 137)
        banner = self.font_title.render(text, True, color)
        bg = pygame.Surface((banner.get_width() + 24, banner.get_height() + 14), pygame.SRCALPHA)
        pygame.draw.rect(bg, (12, 14, 22, 210), bg.get_rect(), border_radius=10)
        pygame.draw.rect(bg, (160, 175, 198, 200), bg.get_rect(), width=2, border_radius=10)
        screen.blit(bg, (hud_rect.centerx - bg.get_width() // 2, hud_rect.bottom + 12))
        screen.blit(
            banner,
            (
                hud_rect.centerx - banner.get_width() // 2,
                hud_rect.bottom + 19,
            ),
        )

    def _draw_health_bar(
        self, screen: "pygame.Surface", center_x: int, top_y: int, width: int, ratio: float, team: int
    ) -> None:
        ratio = _clamp(ratio, 0.0, 1.0)
        rect = pygame.Rect(center_x - width // 2, top_y, width, 6)
        pygame.draw.rect(screen, (20, 24, 28), rect, border_radius=3)
        fill = rect.copy()
        fill.width = int(width * ratio)
        core, accent = self._team_palette(team)
        if fill.width > 0:
            pygame.draw.rect(screen, _lerp_color(core, accent, 0.35), fill, border_radius=3)
        pygame.draw.rect(screen, (220, 220, 220), rect, width=1, border_radius=3)
    def _draw_range_ring(
        self,
        screen: "pygame.Surface",
        x: int,
        y: int,
        range_tiles: float,
        field_rect: "pygame.Rect",
        color: Color,
    ) -> None:
        if range_tiles <= 0:
            return
        px = int(range_tiles * (field_rect.width / self.config.arena_length))
        overlay = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        pygame.draw.circle(overlay, (color[0], color[1], color[2], 60), (x, y), px, 1)
        screen.blit(overlay, (0, 0))

    def _world_to_screen(
        self, world_x: float, world_y: float, field_rect: "pygame.Rect"
    ) -> Tuple[int, int]:
        x_ratio = world_x / self.config.arena_length
        y_ratio = (self.config.arena_half_width - world_y) / (2.0 * self.config.arena_half_width)
        sx = int(field_rect.left + x_ratio * field_rect.width)
        sy = int(field_rect.top + y_ratio * field_rect.height)
        return sx, sy

    def _screen_to_world_x(self, screen_x: int, field_rect: "pygame.Rect") -> float:
        ratio = (screen_x - field_rect.left) / max(1, field_rect.width)
        ratio = _clamp(ratio, 0.0, 1.0)
        return ratio * self.config.arena_length

    def _team_palette(self, team: int) -> Tuple[Color, Color]:
        if team == 0:
            return (78, 192, 245), (90, 130, 250)
        return (245, 126, 88), (230, 164, 72)

    def _entity_palette(self, template_id: str, team: int) -> Tuple[Color, Color]:
        base_team, accent_team = self._team_palette(team)
        seed = _stable_hash(template_id)
        mix = ((seed >> 5) & 255) / 255.0
        hue_shift = _lerp_color((35, 55, 70), (165, 125, 70), mix)
        base = _lerp_color(base_team, hue_shift, 0.34)
        accent = _lerp_color(accent_team, hue_shift, 0.22)
        return base, accent


def main() -> None:
    parser = argparse.ArgumentParser(description="Play local Royale-like prototype (human vs AI).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    client = LocalClient(seed=args.seed)
    client.run()


if __name__ == "__main__":
    main()
