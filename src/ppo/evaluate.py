import torch

from src.common.environment import make_pixel_environment


def evaluate_ppo(
    model,
    seeds=range(1000, 1010),
    device="cpu",
    stack_size=4,
):
    env = make_pixel_environment(stack_size=stack_size)
    scores = []

    model.eval()

    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        episode_score = 0.0

        while True:
            state = torch.as_tensor(observation, device=device).unsqueeze(0)

            with torch.no_grad():
                distribution, _ = model(state)
                action = distribution.probs.argmax(dim=-1).item()

            observation, reward, terminated, truncated, _ = env.step(action)

            # Evaluation uses original rewards, not clipped rewards.
            episode_score += reward

            if terminated or truncated:
                break

        scores.append(episode_score)

    model.train()
    env.close()

    mean_score = sum(scores) / len(scores)
    return mean_score, scores