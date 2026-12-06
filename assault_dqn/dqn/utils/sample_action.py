import torch
import random
from dqn.utils.data import to_nn_input

def sample_action(device, qnet, state, eps=0.2):
    if random.random() < eps:
        return random.randrange(7)
    with torch.no_grad():
        state = torch.from_numpy(state).to(device).unsqueeze(0)
        q = qnet(to_nn_input(state))
    action = q.argmax(dim=-1).item()
    return action
