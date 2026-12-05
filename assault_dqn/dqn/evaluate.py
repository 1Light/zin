import torch
from dqn.utils.env import make_env
from dqn.utils.sample_action import sample_action

def evaluate(
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        seed = 0,
        qnet = None,
        frame_stack = 4,
        obs_type = "pixels"
):
    # same observation as in training; the score is always the raw, unclipped game score
    eval_env = make_env(frame_stack=frame_stack, obs_type=obs_type)

    s, info = eval_env.reset(seed=seed)

    terminated, truncated, total_return = False, False, 0
    while not terminated and not truncated:

        a = sample_action(device, qnet, s, eps=0.01)
        s_next, r, terminated, truncated, _ = eval_env.step(a)

        s, total_return = s_next, total_return + r

    eval_env.close()
    return total_return
