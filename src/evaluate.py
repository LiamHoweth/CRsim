from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .actions import PlayCardAction
from .agents import HeuristicAgent, RandomAgent
from .engine import GameEngine
from .game_config import GameConfig

try:
    from stable_baselines3 import PPO
except ImportError:  # pragma: no cover
    PPO = None


class AgentAdapter:
    def act(self, engine: GameEngine, player_id: int, player_obs: Dict[str, Any]) -> PlayCardAction:
        raise NotImplementedError


class RandomAgentAdapter(AgentAdapter):
    def __init__(self, seed: int = 0) -> None:
        self.agent = RandomAgent(seed=seed)

    def act(self, engine: GameEngine, player_id: int, player_obs: Dict[str, Any]) -> PlayCardAction:
        _ = player_obs
        return self.agent.act(engine, player_id)


class HeuristicAgentAdapter(AgentAdapter):
    def __init__(self) -> None:
        self.agent = HeuristicAgent()

    def act(self, engine: GameEngine, player_id: int, player_obs: Dict[str, Any]) -> PlayCardAction:
        _ = player_obs
        return self.agent.act(engine, player_id)


class LogitPolicyAgent(AgentAdapter):
    def __init__(self, logits: np.ndarray) -> None:
        self.logits = logits.astype(np.float64)

    def act(self, engine: GameEngine, player_id: int, player_obs: Dict[str, Any]) -> PlayCardAction:
        _ = player_obs
        config = engine.config
        total = (config.hand_size + 1) * 2 * config.x_buckets
        if len(self.logits) != total:
            raise ValueError(f"Expected logits size {total}, got {len(self.logits)}")

        mask = np.zeros(total, dtype=np.float64)
        for legal in engine.get_legal_actions(player_id):
            idx = _action_to_index(legal, config)
            mask[idx] = 1.0
        masked = np.where(mask > 0, self.logits, -1e18)
        best = int(np.argmax(masked))
        return _index_to_action(best, config)


class PpoPolicyAgent(AgentAdapter):
    def __init__(self, model_path: Path) -> None:
        if PPO is None:
            raise ImportError("stable-baselines3 is required to load .zip models.")
        self.model = PPO.load(str(model_path))

    def act(self, engine: GameEngine, player_id: int, player_obs: Dict[str, Any]) -> PlayCardAction:
        vec = np.asarray(player_obs["vector"], dtype=np.float32)
        action, _ = self.model.predict(vec, deterministic=True)
        if isinstance(action, np.ndarray):
            if action.ndim == 0:
                action = [int(action)]
            else:
                action = [int(v) for v in action.tolist()]
        elif isinstance(action, (list, tuple)):
            action = [int(v) for v in action]
        else:
            action = [int(action)]
        if len(action) < 3:
            action = action + [0] * (3 - len(action))
        card_pick, lane, x_bucket = action[0], action[1], action[2]
        card_index = -1 if card_pick >= engine.config.hand_size else card_pick
        lane = 0 if lane <= 0 else 1
        x_bucket = max(0, min(engine.config.x_buckets - 1, x_bucket))
        return PlayCardAction(card_index=card_index, lane=lane, x_bucket=x_bucket)


def build_agent(agent_name: str, model_path: Optional[Path], seed: int) -> AgentAdapter:
    if agent_name == "random":
        return RandomAgentAdapter(seed=seed)
    if agent_name == "heuristic":
        return HeuristicAgentAdapter()
    if agent_name == "model":
        if model_path is None:
            raise ValueError("--model-path is required when agent is `model`.")
        if model_path.suffix == ".npy":
            logits = np.load(model_path)
            return LogitPolicyAgent(logits)
        if model_path.suffix == ".zip":
            return PpoPolicyAgent(model_path)
        raise ValueError("Unsupported model extension. Use .zip (PPO) or .npy (fallback).")
    raise ValueError(f"Unknown agent: {agent_name}")


def run_matches(
    left_agent: AgentAdapter,
    right_agent: AgentAdapter,
    *,
    num_matches: int,
    seed: int,
    config: Optional[GameConfig] = None,
) -> Dict[str, float]:
    cfg = config or GameConfig()
    wins = {0: 0, 1: 0}
    draws = 0
    left_rewards = []
    right_rewards = []

    for match_idx in range(num_matches):
        engine = GameEngine(config=cfg, seed=seed + match_idx)
        obs = engine.get_observation()
        done = False
        max_steps = int(cfg.max_match_time_s / cfg.tick_dt)
        reward_sum = {0: 0.0, 1: 0.0}

        for _ in range(max_steps):
            action_left = left_agent.act(engine, 0, obs["player_0"])
            action_right = right_agent.act(engine, 1, obs["player_1"])
            obs, rewards, done, _ = engine.step(action_left, action_right)
            reward_sum[0] += rewards[0]
            reward_sum[1] += rewards[1]
            if done:
                break

        if engine.state.winner in (0, 1):
            wins[engine.state.winner] += 1
        else:
            draws += 1
        left_rewards.append(reward_sum[0])
        right_rewards.append(reward_sum[1])

    return {
        "matches": float(num_matches),
        "left_win_rate": wins[0] / num_matches,
        "right_win_rate": wins[1] / num_matches,
        "draw_rate": draws / num_matches,
        "left_avg_reward": float(np.mean(left_rewards)),
        "right_avg_reward": float(np.mean(right_rewards)),
    }


def _action_to_index(action: PlayCardAction, config: GameConfig) -> int:
    pick = config.hand_size if action.is_noop else action.card_index
    return pick * (2 * config.x_buckets) + action.lane * config.x_buckets + action.x_bucket


def _index_to_action(index: int, config: GameConfig) -> PlayCardAction:
    block = 2 * config.x_buckets
    pick = index // block
    rem = index % block
    lane = rem // config.x_buckets
    x_bucket = rem % config.x_buckets
    card_index = -1 if pick >= config.hand_size else pick
    return PlayCardAction(card_index=card_index, lane=lane, x_bucket=x_bucket)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Royale-like agents.")
    parser.add_argument("--left", choices=["random", "heuristic", "model"], default="heuristic")
    parser.add_argument("--right", choices=["random", "heuristic", "model"], default="random")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--num-matches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model_path = Path(args.model_path) if args.model_path else None
    left = build_agent(args.left, model_path, seed=args.seed + 7)
    right = build_agent(args.right, model_path, seed=args.seed + 17)
    results = run_matches(left, right, num_matches=args.num_matches, seed=args.seed)

    print("Evaluation Results")
    for key, value in results.items():
        if "rate" in key:
            print(f"- {key}: {value:.3f}")
        else:
            print(f"- {key}: {value:.4f}" if "reward" in key else f"- {key}: {int(value)}")


if __name__ == "__main__":
    main()
