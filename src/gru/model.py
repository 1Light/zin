import torch
from torch import nn


class ActionGRU(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=7,
            embedding_dim=16,
        )

        self.gru = nn.GRU(
            input_size=16,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
        )

        self.output = nn.Linear(128, 7)

    def forward(self, actions):
        # actions: (batch_size, 32)
        embedded = self.embedding(actions)

        # Process the sequence and retrieve the final hidden state.
        _, hidden = self.gru(embedded)

        # hidden: (1, batch_size, 128)
        final_hidden = hidden[-1]

        # Return seven action scores per example.
        return self.output(final_hidden)