# logging / replay for game trajectories
import torch 

class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim):
        self.states = torch.zeros(capacity, obs_dim)
        self.actions = torch.zeros(capacity, dtype=torch.long)
        self.rewards = torch.zeros(capacity)
        self.next_states = torch.zeros(capacity, obs_dim)
        self.dones = torch.zeros(capacity, dtype=torch.bool)
        self.masks = torch.zeros(capacity, act_dim, dtype=torch.bool)
        self.idx = 0
        self.size = 0
        self.capacity = capacity
    def add(self, state, action, reward, next_state, done, mask):
        i = self.idx % self.capacity
        self.states[i] = torch.as_tensor(state, dtype=torch.float32)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.next_states[i] = torch.as_tensor(next_state, dtype=torch.float32)
        self.dones[i] = bool(done)
        self.masks[i] = torch.as_tensor(mask, dtype=torch.bool)
        self.idx += 1
        self.size = min(self.size + 1, self.capacity)
    def sample(self, batch_size):
        indices = torch.randint(0, self.size, (batch_size,))
        return (self.states[indices], self.actions[indices], self.rewards[indices],
                self.next_states[indices], self.dones[indices], self.masks[indices])
