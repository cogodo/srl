import pickle
import numpy as np

with open("checkpoints/rewards_step10000.pkl", "rb") as f:
    rewards = pickle.load(f)

print(f"Total episodes: {len(rewards)}")
print(f"Last 50 avg reward: {np.mean(rewards[-50:]):.2f}")
print(f"Best episode reward: {max(rewards):.2f}")
print(f"Worst episode reward: {min(rewards):.2f}")