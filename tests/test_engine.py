from __future__ import annotations

from src.actions import PlayCardAction
from src.engine import GameEngine


def _snapshot(engine: GameEngine) -> dict:
    entities = sorted(
        (
            e.entity_id,
            e.kind,
            e.team,
            e.lane,
            round(e.x, 4),
            round(e.y, 4),
            round(e.hp, 4),
            round(e.max_hp, 4),
            e.template_id,
        )
        for e in engine.state.entities.values()
    )
    players = {
        player_id: {
            "energy": round(player.energy, 4),
            "hand": [(card.card_id, card.level) for card in player.hand.cards],
            "preview": [(card.card_id, card.level) for card in player.hand.preview],
            "illegal": player.illegal_actions,
        }
        for player_id, player in engine.state.players.items()
    }
    return {
        "time_s": round(engine.state.time_s, 4),
        "step_count": engine.state.step_count,
        "done": engine.state.done,
        "winner": engine.state.winner,
        "entities": entities,
        "players": players,
    }


def test_same_seed_and_actions_are_deterministic() -> None:
    e1 = GameEngine(seed=11)
    e2 = GameEngine(seed=11)

    scripted = [
        (PlayCardAction(0, 0, 3), PlayCardAction.noop()),
        (PlayCardAction.noop(), PlayCardAction(0, 1, 3)),
        (PlayCardAction(1, 0, 5), PlayCardAction.noop()),
        (PlayCardAction.noop(), PlayCardAction.noop()),
    ]

    for _ in range(40):
        scripted.append((PlayCardAction.noop(), PlayCardAction.noop()))

    for left, right in scripted:
        e1.step(left, right)
        e2.step(left, right)

    assert _snapshot(e1) == _snapshot(e2)


def test_illegal_action_penalty_applied() -> None:
    engine = GameEngine(seed=3)
    _, rewards, _, info = engine.step(PlayCardAction(card_index=99, lane=0, x_bucket=0), None)
    assert rewards[0] < 0
    assert info["illegal_actions_step"][0] == 1


def test_energy_constraints_block_play() -> None:
    engine = GameEngine(seed=5)
    engine.state.players[0].energy = 0.0
    unit_count_before = len([e for e in engine.state.entities.values() if e.kind == "unit"])
    engine.step(PlayCardAction(card_index=0, lane=0, x_bucket=2), PlayCardAction.noop())
    unit_count_after = len([e for e in engine.state.entities.values() if e.kind == "unit"])
    assert unit_count_after == unit_count_before
    assert engine.state.players[0].illegal_actions >= 1


def test_energy_regenerates_at_expected_rate() -> None:
    engine = GameEngine(seed=7)
    engine.state.players[0].energy = 0.0
    for _ in range(40):
        engine.step(PlayCardAction.noop(), PlayCardAction.noop())
    assert engine.state.players[0].energy == 1.0


def test_tower_kills_low_hp_unit() -> None:
    engine = GameEngine(seed=13)
    template = engine.config.scaled_template("stone_warrior", level=1)
    unit = engine._build_unit_from_template(
        team=0,
        lane=0,
        x=22.0,
        y=engine.config.lane_index_to_y(0),
        template=template,
        now=engine.state.time_s,
    )
    unit.hp = 100.0
    unit.max_hp = 100.0
    engine.state.add_entity(unit)

    killed = False
    for _ in range(180):
        engine.step(PlayCardAction.noop(), PlayCardAction.noop())
        if unit.entity_id not in engine.state.entities:
            killed = True
            break

    assert killed
