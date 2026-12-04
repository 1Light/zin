import torch

def to_nn_input(x: torch.tensor):
    return x.float() / 255.0