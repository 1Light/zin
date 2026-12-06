import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_ACTIONS = 7

class DuelingHead(nn.Module):
    """Dueling head (Wang et al., 2016): separate value and advantage streams on the same
    features, combined as Q(s, a) = V(s) + A(s, a) - mean_a' A(s, a'). Subtracting the mean
    makes V and A identifiable; the argmax over actions is that of A."""
    def __init__(self, n_in, n_hidden = 512, n_actions = N_ACTIONS):
        super(DuelingHead, self).__init__()
        self.value = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_actions))

    def forward(self, features):
        v, a = self.value(features), self.advantage(features)
        return v + a - a.mean(dim=-1, keepdim=True)

class QNet(nn.Module):
    def __init__(self, obs_space = (4, 84, 84), dueling = False):
        super(QNet, self).__init__()
        c, h, w = obs_space
        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        with torch.no_grad():
            n_flat = self.conv(torch.zeros(1, c, h, w)).shape[1]
        if dueling:
            # each stream gets its own 512-unit layer, as in the dueling paper
            self.affine = DuelingHead(n_flat)
        else:
            self.affine = nn.Sequential(
                nn.Linear(n_flat, 512), nn.ReLU(),
                nn.Linear(512, N_ACTIONS)
            )

    def forward(self, x):
        # x: (c, h, w)
        return self.affine(self.conv(x))

class RamQNet(nn.Module):
    """Q-network for stacked RAM input (k, 128). RAM has no spatial layout, so the conv
    stack is replaced by a fully connected layer; the 512-unit head matches QNet."""
    def __init__(self, obs_space = (4, 128), dueling = False):
        super(RamQNet, self).__init__()
        k, n_bytes = obs_space
        if dueling:
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(k * n_bytes, 512), nn.ReLU(),
                DuelingHead(512)
            )
        else:
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(k * n_bytes, 512), nn.ReLU(),
                nn.Linear(512, 512), nn.ReLU(),
                nn.Linear(512, N_ACTIONS)
            )

    def forward(self, x):
        # x: (batch, k, 128), bytes scaled to [0, 1]
        return self.net(x)

def make_qnet(frame_stack = 4, obs_type = "pixels", dueling = False):
    """Network matching the observation built by dqn.utils.env.make_env."""
    from dqn.utils.env import obs_shape
    shape = obs_shape(frame_stack, obs_type)
    return QNet(shape, dueling) if obs_type == "pixels" else RamQNet(shape, dueling)
