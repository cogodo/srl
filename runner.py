import pickle
import torch
from environment import SolitaireEnv
from agent import DQNAgent
import gymnasium as gym
import wandb
import time
import numpy as np

TOTAL_STEPS = 100_000
SAVE_EVERY = 10_000
CHECKPOINT_PATH = "checkpoints/"

def main(num_envs):

    wandb.init(project="solitaire-rl", mode="offline")
  

    envs = gym.vector.AsyncVectorEnv([
        lambda: SolitaireEnv(seed=None) for _ in range(num_envs)
        ])
    agent = DQNAgent(init_eps=1.0, eps_decay=0.995, eps_min=0.01)

    episode_rewards = []
    obs, info = envs.reset()

    tau = 0.005

    cumulative_rewards = np.zeros(num_envs)
    episode_count = 0
    t0 = time.time()

    for step in range(TOTAL_STEPS):
        actions = agent.select_actions_batched(obs, info["action_mask"])
        next_obs, rewards, terminated, truncated, info = envs.step(actions)

        for i in range(num_envs):
            agent.replaybuffer.add(obs[i], actions[i], rewards[i],
                                   next_obs[i], terminated[i], info["action_mask"][i])

        if step % 4 == 0:
            agent.train_step()
            agent.update_target(tau)

        obs = next_obs

        cumulative_rewards += rewards
        done = terminated | truncated
        for idx in range(num_envs):
            if done[idx]:
                episode_rewards.append(cumulative_rewards[idx])
                episode_count += 1
                cumulative_rewards[idx] = 0.0
                agent.eps = max(agent.eps_min, agent.eps * agent.eps_decay)
                wandb.log({
                    "episode_reward": episode_rewards[-1],
                    "epsilon": agent.eps,
                    "episode": episode_count,
                })

        if step % 200 == 0:
            elapsed = time.time() - t0
            steps_per_sec = (step + 1) / elapsed
            if episode_rewards:
                avg = sum(episode_rewards[-50:]) / len(episode_rewards[-50:])
                print(f"step {step} | episodes: {episode_count} | avg reward (last 50): {avg:.2f} "
                      f"| eps: {agent.eps:.3f} | buf: {agent.replaybuffer.size} | {steps_per_sec:.0f} steps/s")
            wandb.log({
                "steps_per_sec": steps_per_sec,
                "buffer_size": agent.replaybuffer.size,
            }, commit=False)

        if step % SAVE_EVERY == 0 and step > 0:
            torch.save(agent.qnet.state_dict(), f"{CHECKPOINT_PATH}qnet_step{step}.pt")
            with open(f"{CHECKPOINT_PATH}rewards_step{step}.pkl", "wb") as f:
                pickle.dump(episode_rewards, f)
            print(f"  -> saved checkpoint at step {step}")

    envs.close()

if __name__ == "__main__":
    num_envs = 16
    main(num_envs)
