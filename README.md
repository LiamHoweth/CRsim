# Royale-Like AI Training Prototype

Local, deterministic 1v1 lane-strategy simulator inspired by the genre (no third-party IP/assets used).  
Includes:
- Headless deterministic engine (`GameEngine`)
- Gymnasium wrapper (`RoyaleLikeEnv`)
- Baseline agents (random + heuristic)
- Local Pygame client
- Training and evaluation scripts
- Pytest tests for core behavior

## Project Structure

```text
crSim/
  src/
    __init__.py
    actions.py
    agents.py
    cards.py
    engine.py
    entities.py
    evaluate.py
    game_config.py
    gym_wrapper.py
    play.py
    state.py
    train.py
    train_selfplay.py
  assets/
    README.md
    sprites/
      .gitkeep
  tests/
    test_engine.py
  README.md
```

## Requirements

- Python 3.11+
- Optional extras:
  - `pygame` for local client
  - `gymnasium` for RL env
  - `stable-baselines3` for PPO training
  - `pytest` for tests

Install minimal:

```bash
pip install pytest numpy
```

Install full:

```bash
pip install numpy pytest pygame gymnasium stable-baselines3
```

## Quick Start

Run tests:

```bash
pytest -q
```

Run a short headless sanity loop:

```bash
python -c "from src.engine import GameEngine; e=GameEngine(seed=1); [e.step(None,None) for _ in range(20)]; print(e.render())"
```

Play locally (human vs heuristic AI):

```bash
python -m src.play --seed 1
```

The client now includes:
- animated arena background and river
- layered unit/building visuals with health bars
- projectile trails, spell telegraphs, and destruction particles
- card-based bottom HUD with clickable hand selection

Optional sprite overrides are supported via `assets/sprites/*.png` (see `assets/README.md`).

Controls:
- `1/2/3/4`: select hand card
- Left click: place selected card
- `Space`: pause/resume
- `S`: slow-mo toggle
- `D`: debug overlay
- `R`: reset match
- `Esc`: quit

## Training

Train self-play:

```bash
python -m src.train_selfplay --seed 1 --out checkpoints/selfplay_policy
```

Behavior:
- If `stable-baselines3` is installed: trains PPO and saves `checkpoints/selfplay_policy.zip`
- Otherwise: trains a lightweight fallback policy gradient and saves `checkpoints/selfplay_policy.npy`

## Evaluation

Heuristic vs random:

```bash
python -m src.evaluate --left heuristic --right random --num-matches 100
```

Model vs heuristic:

```bash
python -m src.evaluate --left model --right heuristic --model-path checkpoints/selfplay_policy.zip --num-matches 50
```

Fallback model:

```bash
python -m src.evaluate --left model --right random --model-path checkpoints/selfplay_policy.npy --num-matches 50
```

## Determinism and Replay

Deterministic behavior is enforced by:
- Fixed timestep (`tick_dt`, default `0.05s`)
- Single seeded RNG per match
- Explicit action log entries with timestamp and seed
- `GameEngine.serialize_state()` and `GameEngine.serialize_replay()`

Reproduce a run by replaying the same seed + action sequence.

## Mechanics Implemented

- Two lanes (top/bottom), two players
- Lane towers + base structures with auto-attacks
- Energy regen (`+1 / 2s`, cap `10`)
- Deck of 8, hand of 4 + preview
- Card play consumes energy, cycles card to deck bottom
- Unit/spell/building archetypes with optional abilities:
  - shield, slow, splash, anti-air bonus, death bomb, taunt, heal aura/pulse, invisibility
- Reward shaping:
  - positive for damage dealt
  - negative for damage taken
  - win/loss terminal reward
  - illegal action penalty

## Progression Model

`GameConfig` includes tunable progression:
- Card levels (`1..10` by default)
- ~10% stat scaling per level
- Upgrade cost formulas by rarity (cards + gold)
- King XP gain formula per upgrade

## Add New Cards / Balance

1. Add a new `CardTemplate` in `src/game_config.py`.
2. Set role-specific fields (cost, hp, damage, speed, range, abilities).
3. Add the card ID to `default_deck_ids` or custom deck construction.
4. Run tests and a short simulation/eval pass.

## Testing Scope

Current tests cover:
- Same seed + same actions => same outcomes
- Illegal action penalty
- Energy constraints + regen
- Tower combat kill sanity
