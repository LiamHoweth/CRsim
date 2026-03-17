from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .actions import PlayCardAction
from .agents import RandomAgent
from .engine import GameEngine
from .game_config import GameConfig

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    gym = None
    spaces = None


if gym is not None:

    class RoyaleLikeEnv(gym.Env):
        metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

        def __init__(
            self,
            config: Optional[GameConfig] = None,
            *,
            seed: int = 0,
            opponent_agent: Optional[Any] = None,
            render_mode: Optional[str] = None,
        ) -> None:
            super().__init__()
            self.config = config or GameConfig()
            self.engine = GameEngine(config=self.config, seed=seed)
            self.opponent_agent = opponent_agent or RandomAgent(seed=seed + 1)
            self.render_mode = render_mode

            obs = self.engine.get_observation()["player_0"]["vector"]
            obs_dim = len(obs)

            self.action_space = spaces.MultiDiscrete(
                [self.config.hand_size + 1, 2, self.config.x_buckets]
            )
            self.observation_space = spaces.Box(
                low=-1.0,
                high=1.0,
                shape=(obs_dim,),
                dtype=np.float32,
            )

        def reset(
            self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
        ) -> Tuple[np.ndarray, Dict[str, Any]]:
            super().reset(seed=seed)
            _ = options
            obs = self.engine.reset(seed=seed if seed is not None else self.engine.seed)
            vec = np.asarray(obs["player_0"]["vector"], dtype=np.float32)
            info = {"structured": obs["player_0"]["structured"]}
            return vec, info

        def step(
            self, action: Tuple[int, int, int]
        ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
            player_action = self._decode_action(action)
            opponent_action = self.opponent_agent.act(self.engine, 1)
            obs, rewards, done, info = self.engine.step(player_action, opponent_action)
            vec = np.asarray(obs["player_0"]["vector"], dtype=np.float32)
            reward = float(rewards[0])
            terminated = bool(done)
            truncated = False
            info["structured"] = obs["player_0"]["structured"]
            info["opponent_reward"] = float(rewards[1])
            return vec, reward, terminated, truncated, info

        def step_both(
            self, action_left: Tuple[int, int, int], action_right: Tuple[int, int, int]
        ) -> Tuple[np.ndarray, np.ndarray, Dict[int, float], bool, Dict[str, Any]]:
            left = self._decode_action(action_left)
            right = self._decode_action(action_right)
            obs, rewards, done, info = self.engine.step(left, right)
            vec0 = np.asarray(obs["player_0"]["vector"], dtype=np.float32)
            vec1 = np.asarray(obs["player_1"]["vector"], dtype=np.float32)
            return vec0, vec1, rewards, done, info

        def render(self) -> Any:
            mode = self.render_mode or "human"
            return self.engine.render(mode=mode)

        def close(self) -> None:
            return None

        def get_action_mask(self, player_id: int = 0) -> np.ndarray:
            total = int(np.prod(self.action_space.nvec))
            mask = np.zeros(total, dtype=np.int8)
            legal = self.engine.get_legal_actions(player_id)
            for action in legal:
                encoded = self._encode_action(action)
                index = self._flatten_action(encoded)
                mask[index] = 1
            return mask

        def _decode_action(self, action: Tuple[int, int, int]) -> PlayCardAction:
            card_pick, lane, x_bucket = int(action[0]), int(action[1]), int(action[2])
            if card_pick >= self.config.hand_size:
                card_index = -1
            else:
                card_index = card_pick
            return PlayCardAction(card_index=card_index, lane=lane, x_bucket=x_bucket)

        def _encode_action(self, action: PlayCardAction) -> Tuple[int, int, int]:
            if action.is_noop:
                return self.config.hand_size, 0, 0
            return action.card_index, action.lane, action.x_bucket

        def _flatten_action(self, action: Tuple[int, int, int]) -> int:
            card_pick, lane, x_bucket = action
            return card_pick * (2 * self.config.x_buckets) + lane * self.config.x_buckets + x_bucket

else:  # pragma: no cover

    class RoyaleLikeEnv:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = args, kwargs
            raise ImportError("gymnasium is required for RoyaleLikeEnv. Install with `pip install gymnasium`.")
