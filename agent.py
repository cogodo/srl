# RL agent to interact with game
from replay import ReplayBuffer
import torch.nn as nn
import torch
from torch.optim import AdamW


class QNetwork(nn.Module):
    def __init__(self, obs_size, action_size, hidden_size=512):
        super().__init__()
        self.l1 = nn.Linear(obs_size, hidden_size)
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = self.l1(x)
        x = self.relu(x)
        x = self.l2(x)
        x = self.relu(x)
        x = self.l3(x)
        return x

class DQNAgent():
    def __init__(self, init_eps, eps_decay, eps_min, gamma=0.99, batch_size=128, target_update_freq=8000, obs_dim=185, act_dim=842):
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.target = QNetwork(obs_dim, act_dim).to(self.device)
        self.qnet = QNetwork(obs_dim, act_dim).to(self.device)
        self.replaybuffer = ReplayBuffer(1_000_000, obs_dim, act_dim)
        self.optimizer = AdamW(params=self.qnet.parameters())

        self.eps = init_eps
        self.eps_decay = eps_decay
        self.eps_min = eps_min

        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq

        
    def select_action(self, obs, action_mask):
        mask = torch.tensor(action_mask, dtype=torch.bool)
        with torch.no_grad():
            q_values = self.qnet(torch.tensor(obs).unsqueeze(0)).squeeze(0)
            q_values[~mask] = float('-inf')
            legal_actions = torch.where(mask)[0]

            if torch.rand(1).item() < self.eps:
                return legal_actions[torch.randint(len(legal_actions), (1,))].item()
            else:
                return torch.argmax(q_values).item()


    def select_actions_batched(self, obs_batch, mask_batch):
        masks = torch.as_tensor(mask_batch, dtype=torch.bool)
        with torch.no_grad():
            q_values = self.qnet(torch.as_tensor(obs_batch, dtype=torch.float32).to(self.device))
            q_values = q_values.cpu()
        q_values[~masks] = float('-inf')

        actions = torch.argmax(q_values, dim=1)

        rand_mask = torch.rand(len(obs_batch)) < self.eps
        for i in torch.where(rand_mask)[0]:
            legal = torch.where(masks[i])[0]
            if len(legal) == 0:
                continue
            actions[i] = legal[torch.randint(len(legal), (1,))]

        return actions.numpy()


    def train_step(self):
        if self.replaybuffer.size < self.batch_size:
            return
                
        states, actions, rewards, next_states, terminated, action_masks = self.replaybuffer.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        terminated = terminated.to(self.device)
        action_masks = action_masks.to(self.device)

        q_vals = self.qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q = self.target(next_states)
            next_q[~action_masks] = float('-inf')
            max_next_q = next_q.max(dim=1).values
            targets = rewards + self.gamma * max_next_q * (~terminated).float()

        loss = nn.functional.mse_loss(q_vals, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


    def update_target(self, tau):
        for target_param, param in zip(self.target.parameters(), self.qnet.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)


