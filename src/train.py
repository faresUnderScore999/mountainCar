"""Training loop for tabular Q-learning on MountainCar-v0.

Usage (from the project root):
    PYTHONPATH=src python src/train.py --episodes 3000 --pos-bins 20 --vel-bins 20

A fast smoke test:
    PYTHONPATH=src python src/train.py --episodes 500 --pos-bins 20 --vel-bins 20

Saves q_table.npy, rewards.npy, steps.npy and success.npy into results/.
"""

import argparse
import os

import numpy as np
import gymnasium as gym

from discretizer import StateDiscretizer
from agent import QLearningAgent

ENV_NAME = "MountainCar-v0"
RESULTS_DIR = "results"
GOAL_POSITION = 0.5
PRINT_EVERY = 200


def parse_args():
    parser = argparse.ArgumentParser(description="Train Q-learning on MountainCar-v0")
    parser.add_argument("--episodes", type=int, default=3000,
                        help="Number of training episodes")
    parser.add_argument("--pos-bins", type=int, default=20,
                        help="Number of discrete position bins")
    parser.add_argument("--vel-bins", type=int, default=20,
                        help="Number of discrete velocity bins")
    parser.add_argument("--alpha", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--epsilon", type=float, default=1.0,
                        help="Initial exploration rate")
    parser.add_argument("--epsilon-decay", type=float, default=0.995,
                        help="Per-episode epsilon decay multiplier")
    parser.add_argument("--epsilon-min", type=float, default=0.01,
                        help="Minimum epsilon value")
    parser.add_argument("--render-every", type=int, default=0,
                        help="Render every N episodes (0 = never render)")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    return parser.parse_args()


def run_episode(env, discretizer, agent):
    """Run a single episode and return (total_reward, steps, success)."""
    obs, _ = env.reset()
    state_idx = discretizer.discretize(obs)

    total_reward = 0.0
    steps = 0
    success = False

    while True:
        action = agent.select_action(state_idx)
        next_obs, reward, terminated, truncated, _ = env.step(action)

        next_state_idx = discretizer.discretize(next_obs)
        agent.update(state_idx, action, reward, next_state_idx, terminated)

        state_idx = next_state_idx
        total_reward += reward
        steps += 1

        if next_obs[0] >= GOAL_POSITION:
            success = True

        if terminated or truncated:
            break

    return total_reward, steps, success


def main():
    args = parse_args()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    np.random.seed(args.seed)

    discretizer = StateDiscretizer(pos_bins=args.pos_bins, vel_bins=args.vel_bins)
    agent = QLearningAgent(
        args.pos_bins, args.vel_bins,
        alpha=args.alpha, gamma=args.gamma,
        epsilon=args.epsilon, epsilon_decay=args.epsilon_decay,
        epsilon_min=args.epsilon_min,
    )

    # Fast environment for training
    base_env = gym.make(ENV_NAME, render_mode=None)
    # Optional human-rendered environment to watch selected episodes
    vis_env = gym.make(ENV_NAME, render_mode="human") if args.render_every > 0 else None

    rewards = []
    steps_list = []
    successes = []

    for episode in range(1, args.episodes + 1):
        env = vis_env if (vis_env is not None and episode % args.render_every == 0) else base_env

        reward, steps, success = run_episode(env, discretizer, agent)
        agent.decay_epsilon()

        rewards.append(reward)
        steps_list.append(steps)
        successes.append(1 if success else 0)

        if episode % PRINT_EVERY == 0:
            avg_reward = float(np.mean(rewards[-PRINT_EVERY:]))
            success_rate = float(np.mean(successes[-PRINT_EVERY:])) * 100.0
            print(
                f"Episode {episode:5d}: "
                f"Avg Reward (last {PRINT_EVERY}) = {avg_reward:7.2f}, "
                f"Success Rate = {success_rate:5.1f}%, "
                f"Epsilon = {agent.epsilon:.3f}"
            )

    base_env.close()
    if vis_env is not None:
        vis_env.close()

    np.save(os.path.join(RESULTS_DIR, "q_table.npy"), agent.q_table)
    np.save(os.path.join(RESULTS_DIR, "rewards.npy"), np.array(rewards))
    np.save(os.path.join(RESULTS_DIR, "steps.npy"), np.array(steps_list))
    np.save(os.path.join(RESULTS_DIR, "success.npy"), np.array(successes))
    print(f"Training complete. Results saved to ./{RESULTS_DIR}/")


if __name__ == "__main__":
    main()