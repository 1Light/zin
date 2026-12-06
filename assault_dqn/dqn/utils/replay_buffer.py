import torch

class ReplayBuffer():
    def __init__(self, device, capacity, obs_shape=(4, 84, 84)):
        self.device = device
        self.s = torch.empty((capacity, *obs_shape),
                             dtype=torch.uint8, device=device)
        self.s_next = torch.empty((capacity, *obs_shape),
                             dtype=torch.uint8, device=device)
        self.a = torch.empty(capacity, dtype=torch.uint8, device=device)
        self.r = torch.empty(capacity, dtype=torch.float32, device=device)
        self.terminated = torch.empty(capacity, dtype=torch.uint8, device=device)
        self.capacity, self.idx, self.size = capacity, 0, 0

    def push(self, s, a, r, s_next, terminated):
        i = self.idx
        self.s[i] = torch.from_numpy(s) # cautious: share memory with original
        self.s_next[i] = torch.from_numpy(s_next)
        self.a[i], self.r[i], self.terminated[i] = a, r, terminated
        self.idx = i + 1 if i < self.capacity - 1 else 0
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return (self.s[idx], self.a[idx], self.r[idx], self.s_next[idx], self.terminated[idx])
