import torch

from src.ppo.loss import compute_ppo_loss


def update_ppo(
    model,
    optimizer,
    rollout,
    advantages,
    returns,
    device="cpu",
    clip_range=0.2,
    entropy_coef=0.01,
    value_coef=0.5,
    minibatch_size=256,
    num_epochs=4,
):
    # Normalize advantages across the entire rollout.
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )

    num_steps = len(rollout["actions"])
    total_losses = []

    # Reuse the rollout for multiple training epochs.
    for epoch in range(num_epochs):
        indices = torch.randperm(num_steps)

        # Process one minibatch at a time.
        for start in range(0, num_steps, minibatch_size):
            batch_indices = indices[start:start + minibatch_size]

            observations = rollout["observations"][batch_indices].to(device)
            actions = rollout["actions"][batch_indices].to(device)
            old_log_probs = rollout["log_probs"][batch_indices].to(device)
            batch_advantages = advantages[batch_indices].to(device)
            batch_returns = returns[batch_indices].to(device)

            # Calculate actor, critic, and entropy losses.
            total_loss, actor_loss, critic_loss, entropy = compute_ppo_loss(
                model,
                observations,
                actions,
                old_log_probs,
                batch_advantages,
                batch_returns,
                clip_range=clip_range,
                value_coef=value_coef,
                entropy_coef=entropy_coef,
            )

            # Update the neural network.
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)    # gradient clipping to avoid exploding gradients.
            optimizer.step()

            total_losses.append(total_loss.item())

    return sum(total_losses) / len(total_losses)