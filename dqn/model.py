import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class QNet(nn.Module):
    def __init__(self, obs_space = (4, 84, 84)):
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
        self.affine = nn.Sequential(
            nn.Linear(n_flat, 512), nn.ReLU(),
            nn.Linear(512, 7)
        )

    def forward(self, x):
        # x: (c, h, w)
        return self.affine(self.conv(x))

class RamQNet(nn.Module):
    """Q-network for stacked RAM input (k, 128). RAM has no spatial layout, so the conv
    stack is replaced by a fully connected layer; the 512-unit head matches QNet."""
    def __init__(self, obs_space = (4, 128)):
        super(RamQNet, self).__init__()
        k, n_bytes = obs_space
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(k * n_bytes, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 7)
        )

    def forward(self, x):
        # x: (batch, k, 128), bytes scaled to [0, 1]
        return self.net(x)

def make_qnet(frame_stack = 4, obs_type = "pixels"):
    """Network matching the observation built by dqn.utils.env.make_env."""
    from dqn.utils.env import obs_shape
    shape = obs_shape(frame_stack, obs_type)
    return QNet(shape) if obs_type == "pixels" else RamQNet(shape)
