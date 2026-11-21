import torch


def collect_rollout(env, model, num_steps=2048, observation=None, device="cpu"):
    # Reset only for the first rollout.
    if observation is None:
        observation, info = env.reset()

    observations = []
    actions = []
    clipped_rewards = []
    original_rewards = []
    log_probs = []
    values = []
    next_values = []
    terminated_flags = []
    truncated_flags = []

    for step in range(num_steps):
        # Prepare the current observation for the neural network.
        state = torch.as_tensor(observation, device=device).unsqueeze(0)

        # Select an action and estimate the current state's value.
        with torch.no_grad():
            prob_distribution, value = model(state)
            action = prob_distribution.sample()
            log_prob = prob_distribution.log_prob(action) # for training ppo after rollout is collected

        # Execute the selected action.
        next_observation, reward, terminated, truncated, info = env.step(
            action.item()
        )

        # Estimate the next state's value before any reset.
        with torch.no_grad():
            next_state = torch.as_tensor(
                next_observation, device=device
            ).unsqueeze(0)
            _, next_value = model(next_state)

        # Save the experience on the CPU.
        observations.append(torch.as_tensor(observation).clone())
        actions.append(action.item())
        original_rewards.append(float(reward))
        clipped_rewards.append(float((reward > 0) - (reward < 0))) # -1, 0, +1
        log_probs.append(log_prob.item())
        values.append(value.item())
        next_values.append(next_value.item())
        terminated_flags.append(terminated)
        truncated_flags.append(truncated)

        # Reset only when the game actually ends.
        if terminated or truncated:
            observation, info = env.reset()
        else:
            observation = next_observation

    return {
        "observations": torch.stack(observations),
        "actions": torch.tensor(actions, dtype=torch.long),
        "original_rewards": torch.tensor(original_rewards, dtype=torch.float32),
        "clipped_rewards": torch.tensor(clipped_rewards, dtype=torch.float32),
        "log_probs": torch.tensor(log_probs, dtype=torch.float32),
        "values": torch.tensor(values, dtype=torch.float32),
        "next_values": torch.tensor(next_values, dtype=torch.float32),
        "terminated": torch.tensor(terminated_flags, dtype=torch.bool),
        "truncated": torch.tensor(truncated_flags, dtype=torch.bool),
        "final_rollout_observation": observation,
    }