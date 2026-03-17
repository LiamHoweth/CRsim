from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .engine import GameEngine
from .game_config import GameConfig
from .gym_wrapper import RoyaleLikeEnv

try:
    from stable_baselines3 import PPO
except ImportError:  # pragma: no cover
    PPO = None


@dataclass
class FallbackPolicy:
    logits: np.ndarray

    def save(self, path: Path) -> None:
        np.save(path, self.logits)


def train_with_ppo(total_timesteps: int, seed: int, out_path: Path) -> None:
    env = RoyaleLikeEnv(seed=seed)
    model = PPO("MlpPolicy", env, verbose=1, seed=seed, n_steps=1024, batch_size=256)
    model.learn(total_timesteps=total_timesteps)
    model.save(str(out_path))
    env.close()
    print(f"Saved PPO model to {out_path}.zip")


def train_with_fallback(episodes: int, seed: int, out_path: Path) -> None:
    config = GameConfig()
    engine = GameEngine(config=config, seed=seed)
    action_size = (config.hand_size + 1) * 2 * config.x_buckets
    logits = np.zeros(action_size, dtype=np.float64)
    lr = 0.02
    rng = np.random.default_rng(seed)

    for episode in range(episodes):
        engine.reset(seed=seed + episode)
        history: List[Tuple[int, np.ndarray]] = []
        total_reward = 0.0
        max_steps = int(config.max_match_time_s / config.tick_dt)

        for _ in range(max_steps):
            mask0 = _mask_for_player(engine, player_id=0)
            mask1 = _mask_for_player(engine, player_id=1)

            idx0, probs0 = _sample_action_index(logits, mask0, rng)
            idx1, _ = _sample_action_index(logits, mask1, rng)

            a0 = _index_to_action(idx0, config)
            a1 = _index_to_action(idx1, config)

            _, rewards, done, _ = engine.step(a0, a1)
            total_reward += rewards[0]
            history.append((idx0, probs0))
            if done:
                break

        for idx, probs in history:
            grad = -probs
            grad[idx] += 1.0
            logits += lr * total_reward * grad

        if (episode + 1) % 20 == 0:
            print(f"Episode {episode + 1}/{episodes}: reward={total_reward:.4f}")

    policy = FallbackPolicy(logits=logits)
    policy.save(out_path)
    print(f"Saved fallback policy logits to {out_path}")


def _mask_for_player(engine: GameEngine, player_id: int) -> np.ndarray:
    config = engine.config
    total = (config.hand_size + 1) * 2 * config.x_buckets
    mask = np.zeros(total, dtype=np.float64)
    for action in engine.get_legal_actions(player_id):
        idx = _action_to_index(action.card_index, action.lane, action.x_bucket, config)
        mask[idx] = 1.0
    return mask


def _sample_action_index(
    logits: np.ndarray, mask: np.ndarray, rng: np.random.Generator
) -> Tuple[int, np.ndarray]:
    masked_logits = logits.copy()
    masked_logits[mask <= 0] = -1e9
    max_logit = np.max(masked_logits)
    exp = np.exp(masked_logits - max_logit)
    exp *= mask
    probs = exp / np.sum(exp)
    idx = int(rng.choice(len(probs), p=probs))
    return idx, probs


def _action_to_index(card_index: int, lane: int, x_bucket: int, config: GameConfig) -> int:
    pick = config.hand_size if card_index < 0 else card_index
    return pick * (2 * config.x_buckets) + lane * config.x_buckets + x_bucket


def _index_to_action(index: int, config: GameConfig) -> Tuple[int, int, int]:
    lane_size = config.x_buckets
    block = 2 * lane_size
    pick = index // block
    rem = index % block
    lane = rem // lane_size
    x_bucket = rem % lane_size
    card_index = -1 if pick >= config.hand_size else pick
    return int(card_index), int(lane), int(x_bucket)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train self-play agent for RoyaleLikeEnv.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=int, default=50_000, help="PPO timesteps")
    parser.add_argument("--episodes", type=int, default=300, help="Fallback policy episodes")
    parser.add_argument("--out", type=str, default="checkpoints/selfplay_policy")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if PPO is not None:
        train_with_ppo(total_timesteps=args.timesteps, seed=args.seed, out_path=out_path)
    else:
        npy_path = out_path.with_suffix(".npy")
        train_with_fallback(episodes=args.episodes, seed=args.seed, out_path=npy_path)


if __name__ == "__main__":
    main()
