from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping

from .patches import ModeRules, PatchData, load_patch


@dataclass(frozen=True)
class BattleDeck:
    cards: tuple[str, ...]
    tower_troop: str
    evolution_slots: tuple[str, ...] = ()
    hero_slot: str | None = None
    wild_slot: str | None = None


@dataclass
class AccountState:
    player_name: str
    highest_arena: int = 1
    king_journey_level: int = 1
    tower_level: int = 11
    gold: int = 0
    owned_cards: set[str] = field(default_factory=set)
    card_levels: Dict[str, int] = field(default_factory=dict)
    deck: BattleDeck | None = None

    def owns(self, card_id: str) -> bool:
        return card_id in self.owned_cards

    def card_level(self, card_id: str, default: int = 11) -> int:
        return self.card_levels.get(card_id, default)

    def effective_level(self, card_id: str, mode_rules: ModeRules) -> int:
        raw_level = self.card_level(card_id)
        if mode_rules.card_level_cap is None:
            return raw_level
        return min(raw_level, mode_rules.card_level_cap)

    def effective_tower_level(self, mode_rules: ModeRules) -> int:
        if mode_rules.tower_level_cap is None:
            return self.tower_level
        return min(self.tower_level, mode_rules.tower_level_cap)


@dataclass(frozen=True)
class DeckValidationResult:
    ok: bool
    errors: tuple[str, ...] = ()


def default_deck(patch: PatchData) -> BattleDeck:
    return BattleDeck(cards=patch.default_deck, tower_troop=patch.default_tower_troop)


def create_account(
    progression_state: Mapping[str, Any] | None = None,
    *,
    patch_id: str = "live_2026_03_17",
    patch: PatchData | None = None,
) -> AccountState:
    patch = patch or load_patch(patch_id)
    state = dict(progression_state or {})
    owned = set(state.get("owned_cards", patch.cards.keys()))
    levels_input = state.get("card_levels", {})
    card_levels = {str(card_id): int(level) for card_id, level in dict(levels_input).items()}
    for card_id in owned:
        card_levels.setdefault(card_id, 11)
    deck_spec = state.get("deck")
    if isinstance(deck_spec, BattleDeck):
        deck = deck_spec
    else:
        deck = _deck_from_mapping(deck_spec, patch)
    return AccountState(
        player_name=str(state.get("player_name", "Player")),
        highest_arena=int(state.get("highest_arena", 20)),
        king_journey_level=int(state.get("king_journey_level", 15)),
        tower_level=int(state.get("tower_level", 11)),
        gold=int(state.get("gold", 500_000)),
        owned_cards=owned,
        card_levels=card_levels,
        deck=deck,
    )


def validate_deck(
    patch: PatchData,
    mode: str | ModeRules,
    account: AccountState,
    deck: BattleDeck | None = None,
) -> DeckValidationResult:
    rules = patch.mode(mode) if isinstance(mode, str) else mode
    deck = deck or account.deck
    if deck is None:
        return DeckValidationResult(False, ("missing_deck",))

    errors: list[str] = []
    cards = list(deck.cards)
    if len(cards) != 8:
        errors.append("deck_must_have_8_cards")
    if len(set(cards)) != len(cards):
        errors.append("duplicate_cards_not_allowed")

    if deck.tower_troop not in patch.cards:
        errors.append("unknown_tower_troop")
    else:
        tower_blueprint = patch.card(deck.tower_troop)
        if tower_blueprint.kind != "tower_troop":
            errors.append("selected_tower_troop_is_not_tower_troop")

    for card_id in cards:
        if card_id not in patch.cards:
            errors.append(f"unknown_card:{card_id}")
            continue
        blueprint = patch.card(card_id)
        if blueprint.unlock_arena > account.highest_arena:
            errors.append(f"card_locked_by_arena:{card_id}")
        if rules.requires_owned_cards and not account.owns(card_id):
            errors.append(f"card_not_owned:{card_id}")

    if rules.requires_owned_cards and deck.tower_troop and not account.owns(deck.tower_troop):
        errors.append(f"tower_troop_not_owned:{deck.tower_troop}")

    if len(deck.evolution_slots) > rules.special_slots.evolution_slots:
        errors.append("too_many_evolution_slots")
    for card_id in deck.evolution_slots:
        if card_id not in cards:
            errors.append(f"evolution_not_in_deck:{card_id}")
            continue
        blueprint = patch.card(card_id)
        if not blueprint.can_evolve:
            errors.append(f"card_cannot_evolve:{card_id}")

    if deck.hero_slot is not None:
        if rules.special_slots.hero_slots <= 0:
            errors.append("hero_slot_not_available")
        elif deck.hero_slot not in cards:
            errors.append(f"hero_not_in_deck:{deck.hero_slot}")
        else:
            blueprint = patch.card(deck.hero_slot)
            if blueprint.kind != "hero":
                errors.append(f"hero_slot_requires_hero:{deck.hero_slot}")

    if deck.wild_slot is not None:
        if rules.special_slots.wild_slots <= 0:
            errors.append("wild_slot_not_available")
        elif deck.wild_slot not in cards:
            errors.append(f"wild_not_in_deck:{deck.wild_slot}")
        else:
            blueprint = patch.card(deck.wild_slot)
            if blueprint.kind not in {"champion", "hero"} and not blueprint.can_evolve:
                errors.append(f"wild_slot_requires_evo_hero_or_champion:{deck.wild_slot}")

    slotted = {card_id for card_id in deck.evolution_slots}
    if deck.hero_slot:
        if deck.hero_slot in slotted:
            errors.append("hero_slot_card_reused")
        slotted.add(deck.hero_slot)
    if deck.wild_slot:
        if deck.wild_slot in slotted:
            errors.append("wild_slot_card_reused")
        slotted.add(deck.wild_slot)

    return DeckValidationResult(ok=not errors, errors=tuple(errors))


def _deck_from_mapping(value: Any, patch: PatchData) -> BattleDeck:
    if value is None:
        return default_deck(patch)
    if isinstance(value, BattleDeck):
        return value
    data = dict(value)
    cards = tuple(str(card_id) for card_id in data.get("cards", patch.default_deck))
    tower_troop = str(data.get("tower_troop", patch.default_tower_troop))
    evolution_slots = tuple(str(card_id) for card_id in data.get("evolution_slots", ()))
    hero_slot = data.get("hero_slot")
    wild_slot = data.get("wild_slot")
    return BattleDeck(
        cards=cards,
        tower_troop=tower_troop,
        evolution_slots=evolution_slots,
        hero_slot=str(hero_slot) if hero_slot is not None else None,
        wild_slot=str(wild_slot) if wild_slot is not None else None,
    )


__all__ = [
    "AccountState",
    "BattleDeck",
    "DeckValidationResult",
    "create_account",
    "default_deck",
    "validate_deck",
]
