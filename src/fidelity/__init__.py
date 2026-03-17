"""Patch-locked Clash Royale fidelity simulator foundations."""

from .actions import BattleAction, PlacementTile, parse_action
from .engine import BattleMatch
from .env import BattleEnv
from .patches import PatchData, list_patches, load_patch
from .progression import AccountState, BattleDeck, create_account, validate_deck
from .research import GoldenTrace, MeasurementScenario, TraceComparator

__all__ = [
    "AccountState",
    "BattleAction",
    "BattleDeck",
    "BattleEnv",
    "BattleMatch",
    "GoldenTrace",
    "MeasurementScenario",
    "PatchData",
    "PlacementTile",
    "TraceComparator",
    "create_account",
    "list_patches",
    "load_patch",
    "parse_action",
    "validate_deck",
]
