import torch
import torch.nn as nn


class _QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, hidden_layers):
        super(_QNetwork, self).__init__()
        layers = []
        input_dim = state_dim + action_dim
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, s, a):
        return self.network(torch.cat([s, a], dim=-1))


class TwinQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, hidden_layers):
        super(TwinQNetwork, self).__init__()
        self.q1 = _QNetwork(state_dim, action_dim, hidden_dim, hidden_layers)
        self.q2 = _QNetwork(state_dim, action_dim, hidden_dim, hidden_layers)

    def forward(self, s, a):
        return self.q1(s, a), self.q2(s, a)


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim, hidden_layers):
        super(PolicyNetwork, self).__init__()
        layers = []
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        self.fc = nn.Sequential(*layers)
        
        self.mu = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, s):
        x = self.fc(s)
        mu = self.mu(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mu, log_std
