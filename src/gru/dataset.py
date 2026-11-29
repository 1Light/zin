import json
from bisect import bisect_right

import torch
from torch.utils.data import Dataset


class ActionSequenceDataset(Dataset):
    def __init__(self, path, sequence_length=32):
        with open(path) as file:
            data = json.load(file)

        self.sequence_length = sequence_length
        self.episodes = []
        self.offsets = [0]

        for seed in sorted(data["episodes"], key=int):
            actions = data["episodes"][seed]

            if any(action not in range(7) for action in actions):
                raise ValueError(f"Invalid action ID in episode {seed}")

            if len(actions) <= sequence_length:
                continue

            self.episodes.append(
                torch.tensor(actions, dtype=torch.long)
            )

            examples = len(actions) - sequence_length
            self.offsets.append(self.offsets[-1] + examples)

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)

        episode_index = bisect_right(self.offsets, index) - 1
        start = index - self.offsets[episode_index]

        actions = self.episodes[episode_index]

        inputs = actions[start:start + self.sequence_length]
        target = actions[start + self.sequence_length]

        return inputs, target