import torch

from src.common.environment import make_pixel_environment


def evaluate_ppo(
    model,
    seeds=range(1000, 1010),
    device="cpu",
    stack_size=4,
    collect_details=False,
):
    env = make_pixel_environment(stack_size=stack_size)
    scores = []
    episode_details = []

    model.eval()

    for seed in seeds:
        observation, _ = env.reset(seed=seed)
        episode_score = 0.0
        actions = []

        while True:
            state = torch.as_tensor(observation, device=device).unsqueeze(0)

            with torch.no_grad():
                distribution, _ = model(state)
                action = distribution.probs.argmax(dim=-1).item()

            observation, reward, terminated, truncated, _ = env.step(action)

            # Evaluation uses original rewards, not clipped rewards.
            episode_score += reward

            if collect_details:
                actions.append(action)

            if terminated or truncated:
                break

        scores.append(episode_score)

        if collect_details:
            num_actions = env.action_space.n
            episode_length = len(actions)

            # Divide the episode into three consecutive sections.
            first_end = episode_length // 3
            second_end = (2 * episode_length) // 3

            sections = {
                "beginning": actions[:first_end],
                "middle": actions[first_end:second_end],
                "end": actions[second_end:],
            }

            action_counts = [
                actions.count(action_id)
                for action_id in range(num_actions)
            ]

            action_patterns = {
                section_name: [
                    section_actions.count(action_id)
                    for action_id in range(num_actions)
                ]
                for section_name, section_actions in sections.items()
            }

            episode_details.append({
                "environment_seed": seed,
                "score": episode_score,
                "episode_length": episode_length,
                "action_counts": action_counts,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "action_patterns": action_patterns,
            })

    model.train()
    env.close()

    mean_score = sum(scores) / len(scores)

    if collect_details:
        return mean_score, scores, episode_details

    return mean_score, scores