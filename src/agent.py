"""Q-learning agent: Q-table, epsilon-greedy action selection, and updates."""

import numpy as np


class QLearningAgent:
    """Tabular Q-learning agent for the 3-action MountainCar task."""

    def __init__(self, pos_bins, vel_bins, n_actions=3,
                 alpha=0.1, gamma=0.99, epsilon=1.0,
                 epsilon_decay=0.995, epsilon_min=0.01):
        # One Q-value per action in every discrete state cell:
        # shape (pos_bins, vel_bins, n_actions)
        self.q_table = np.zeros((pos_bins, vel_bins, n_actions))
        self.n_actions = n_actions

        # Learning hyperparameters
        self.alpha = alpha          # learning rate
        self.gamma = gamma          # discount factor
        self.epsilon = epsilon      # exploration rate
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

    def select_action(self, state_idx):
        """Pick an action for the given discrete state.

        With probability epsilon, explores with a random action.
        Otherwise exploits by picking the highest-Q action, breaking ties
        randomly so no single action is always preferred at equal value.
        """
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(self.n_actions))

        q_values = self.q_table[state_idx]
        max_q = np.max(q_values)
        best_actions = np.flatnonzero(q_values == max_q)
        return int(np.random.choice(best_actions))

    def update(self, state_idx, action, reward, next_state_idx, terminated):
        """Apply the Q-learning update after one environment step."""
        if terminated:
            # Goal reached: no future rewards beyond this terminal state
            best_next_q = 0.0
        else:
            best_next_q = np.max(self.q_table[next_state_idx])

        td_target = reward + self.gamma * best_next_q
        td_error = td_target - self.q_table[state_idx][action]
        self.q_table[state_idx][action] += self.alpha * td_error

    def decay_epsilon(self):
        """Decay epsilon at the end of each episode (clamped at epsilon_min)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)