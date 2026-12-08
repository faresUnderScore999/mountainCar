import argparse
import time
import numpy as np
import gymnasium as gym

from discretizer import StateDiscretizer


def greedy_action(q_table: np.ndarray, state_idx: tuple[int, int], rng: np.random.Generator) -> int:
    q_values = q_table[state_idx]
    max_val = np.max(q_values)
    best_actions = np.flatnonzero(np.isclose(q_values, max_val))
    return int(rng.choice(best_actions))


def evaluate(
    q_table_path: str = "results/q_table.npy",
    episodes: int = 5,
    pos_bins: int = 20,
    vel_bins: int = 20,
    seed: int = 100,
    delay: float = 0.01,
):
    discretizer = StateDiscretizer(pos_bins=pos_bins, vel_bins=vel_bins)
    q_table = np.load(q_table_path)
    rng = np.random.default_rng(seed)

    env = gym.make("MountainCar-v0", render_mode="human")

    for ep in range(1, episodes + 1):
        obs, _ = env.reset(seed=seed + ep)
        state_idx = discretizer.discretize(obs)

        total_reward = 0.0
        steps = 0
        reached_goal = False

        while True:
            action = greedy_action(q_table, state_idx, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            state_idx = discretizer.discretize(next_obs)

            total_reward += reward
            steps += 1
            if delay > 0:
                time.sleep(delay)

            if terminated or truncated:
                reached_goal = bool(terminated and next_obs[0] >= 0.5)
                break

        status = "GOAL REACHED" if reached_goal else "TIMED OUT"
        print(f"Eval Episode {ep}: {status} | Steps = {steps} | Reward = {total_reward:.1f}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--q-table", type=str, default="results/q_table.npy")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--pos-bins", type=int, default=20)
    parser.add_argument("--vel-bins", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.01)
    args = parser.parse_args()

    evaluate(
        q_table_path=args.q_table,
        episodes=args.episodes,
        pos_bins=args.pos_bins,
        vel_bins=args.vel_bins,
        seed=args.seed,
        delay=args.delay,
    )