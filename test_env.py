import gymnasium as gym

env = gym.make("MountainCar-v0", render_mode="human")
obs, info = env.reset(seed=42)
print("Initial state (position, velocity):", obs)
print("Low bounds:", env.observation_space.low)
print("High bounds:", env.observation_space.high)
print("Action count:", env.action_space.n)

# Quick random-action rollout to verify bounds and termination
obs, info = env.reset(seed=42)
for step in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    pos, vel = obs
    print(f"Step {step+1}: action={action} pos={pos:.4f} vel={vel:.4f} "
          f"reward={reward} terminated={terminated} truncated={truncated}")
    if terminated or truncated:
        break

env.close()