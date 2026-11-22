import torch


def compute_gae(
    rollout,
    gamma=0.99,
    gae_lambda=0.95,
    clip_rewards=True,
):
    # Select which rewards PPO uses for learning.
    reward_key = "clipped_rewards" if clip_rewards else "original_rewards"
    rewards = rollout[reward_key]

    values = rollout["values"]
    next_values = rollout["next_values"]
    terminated = rollout["terminated"]
    truncated = rollout["truncated"]

    advantages = torch.zeros_like(rewards)
    next_advantage = 0.0

    # Calculate advantages backward through the rollout.
    for t in reversed(range(len(rewards))):
        # No future reward remains after natural termination.
        bootstrap = 0.0 if terminated[t] else 1.0

        # Do not mix advantages from different episodes.
        continue_episode = 0.0 if (
            terminated[t] or truncated[t]
        ) else 1.0

        # Temporal Difference (TD) error.
        delta = (
            rewards[t]
            + gamma * bootstrap * next_values[t]
            - values[t]
        )

        # Generalized Advantage Estimation.
        advantages[t] = (
            delta
            + gamma * gae_lambda * continue_episode * next_advantage
        )

        next_advantage = advantages[t].item()

    # Targets used to train the critic.
    returns = advantages + values

    return advantages, returns