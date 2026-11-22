import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, num_actions=7, input_channels=4):
        super().__init__()

        # Extract visual features from the input Atari frames.
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
        )

        # Actor: produces a score for each of the seven actions.
        self.actor = nn.Linear(512, num_actions)

        # Critic: estimates the discounted future reward.
        self.critic = nn.Linear(512, 1)

    def forward(self, observation):
        # Convert image pixels from 0–255 to 0–1.
        x = observation.float() / 255.0

        # Extract features from the game images.
        features = self.cnn(x)

        # Produce the action distribution and state value.
        logits = self.actor(features)
        prob_distribution = Categorical(logits=logits)
        value = self.critic(features).squeeze(-1)

        return prob_distribution, value