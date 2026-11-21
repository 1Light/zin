import torch
import torch.nn.functional as F


def compute_ppo_loss(
    model,
    observations,
    actions,
    old_log_probs,
    advantages,
    returns,
    clip_range=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
):
    # Evaluate the collected actions using the current model.
    distribution, values = model(observations)

    new_log_probs = distribution.log_prob(actions)

    # Compare new action probabilities with the saved old ones.
    ratio = torch.exp(new_log_probs - old_log_probs)

    # PPO clipped actor objective.
    objective1 = ratio * advantages
    objective2 = torch.clamp(
        ratio, 1.0 - clip_range, 1.0 + clip_range
    ) * advantages      # value is between [0.8, 1.2]

    actor_loss = -torch.min(objective1, objective2).mean()  # one loss for the entire minbatch

    # Critic learns to predict the estimated returns.
    critic_loss = F.mse_loss(values, returns)

    # Encourage the actor to retain some exploration.
    entropy = distribution.entropy().mean()  # one entropy for the entire minbatch

    # Total loss used for backpropagation.
    total_loss = (
        actor_loss
        + value_coef * critic_loss
        - entropy_coef * entropy
    )

    return total_loss, actor_loss, critic_loss, entropy