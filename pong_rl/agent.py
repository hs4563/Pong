"""Actor-critic network (separate MLPs for policy and value)."""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


def layer(i, o, std=np.sqrt(2)):
    l = nn.Linear(i, o)
    nn.init.orthogonal_(l.weight, std)
    nn.init.zeros_(l.bias)
    return l


class Agent(nn.Module):
    def __init__(self, obs_dim, n_actions=3, hidden=64):
        super().__init__()
        self.obs_dim, self.hidden = obs_dim, hidden
        self.critic = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(),
                                    layer(hidden, hidden), nn.Tanh(),
                                    layer(hidden, 1, std=1.0))
        self.actor = nn.Sequential(layer(obs_dim, hidden), nn.Tanh(),
                                   layer(hidden, hidden), nn.Tanh(),
                                   layer(hidden, n_actions, std=0.01))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        return Categorical(logits=self.actor(x))

    def act(self, x, greedy=False):
        logits = self.actor(x)
        if greedy:
            return logits.argmax(-1)
        return Categorical(logits=logits).sample()

    def evaluate_actions(self, x, a):
        d = self.dist(x)
        return d.log_prob(a), d.entropy(), self.value(x)
