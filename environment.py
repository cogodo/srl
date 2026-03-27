from typing import SupportsFloat, Any
import gymnasium as gym
from gymnasium import Env
from gymnasium.core import ActType, ObsType
from game import Solitaire
import numpy as np


class SolitaireEnv(Env):
    def __init__(self, render_mode=None, seed=42):
        self.render_mode = render_mode
        self.game = Solitaire(seed=seed)

        self.idx_to_move, self.move_to_idx = self._build_action_tables()
        self.action_space = gym.spaces.Discrete(len(self.idx_to_move), seed=seed)
        self.observation_space = gym.spaces.Box(low=-1, high=51, shape=(185,), dtype=np.float32)

        self.num_steps = 0
        self.max_steps = 1000
        
    def step(self, action: ActType) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        self.num_steps += 1
        if self.num_steps >= self.max_steps:
            truncated = True
        else:
            truncated = False

        reward = -0.05
        self.game.apply_move(self.idx_to_move[action])
        self._legal_moves = self.game.get_legal_moves()


        if "to_foundation" in self.idx_to_move[action][0]:
            reward += 2
        if self.idx_to_move[action][0] == "foundation_to_tableau":
            reward -= 1

        terminated = False

        if self.game.is_won():
            reward += 10
            terminated = True
        elif len(self._legal_moves) == 0:
            reward -= 5
            terminated = True
        
        
        info = {"action_mask": self.action_mask()}
        
        return (self._get_obs(), reward, terminated, truncated, info)

    def close(self):
        # need to "clean up" the env
        pass

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = int(self.np_random.integers(0, 2**31))
        self.game = Solitaire(seed=game_seed)
        self.num_steps = 0
        self._legal_moves = self.game.get_legal_moves()
        obs = self._get_obs()
        info = {"action_mask": self.action_mask()}
        return obs, info
    
    def action_mask(self):
        mask = np.zeros(self.action_space.n, dtype=bool)  # ty:ignore[unresolved-attribute]
        for move in self._legal_moves:
            if move in self.move_to_idx:
                mask[self.move_to_idx[move]] = True
        return mask


    def _build_action_tables(self):
        idx_to_move = {}
        move_to_idx = {}
        idx = 0

        idx_to_move[idx] = ("deal",)
        move_to_idx[("deal",)] = idx
        idx += 1

        idx_to_move[idx] = ("waste_to_foundation",)
        move_to_idx[("waste_to_foundation",)] = idx
        idx += 1

        for dest in range(7):
            move = ("waste_to_tableau", dest)
            idx_to_move[idx] = move
            move_to_idx[move] = idx
            idx += 1

        for src in range(7):
            move = ("tableau_to_foundation", src)
            idx_to_move[idx] = move
            move_to_idx[move] = idx
            idx += 1

        for suit in range(4):
            for dest in range(7):
                move = ("foundation_to_tableau", suit, dest)
                idx_to_move[idx] = move
                move_to_idx[move] = idx
                idx += 1

        for src in range(7):
            for dest in range(7):
                if src == dest:
                    continue
                for k in range(19):
                    move = ("tableau_to_tableau", src, k, dest)
                    idx_to_move[idx] = move
                    move_to_idx[move] = idx
                    idx += 1

        return idx_to_move, move_to_idx

    def _get_obs(self):
        # map state map to tensor
        state = self.game.get_state()
        return np.concatenate([
            state["tableau"].flatten(),
            state["foundations"],
            state["waste"],
            state["stock"],              
        ]).astype(np.float32)

    def render(self):
        pass
