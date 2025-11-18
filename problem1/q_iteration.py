"""
Q-Iteration algorithm for solving MDPs.
"""

import numpy as np
from typing import Tuple, Optional
from environment import GridWorldEnv


class QIteration:
    """
    Q-Iteration solver for gridworld MDP.

    Computes optimal action-value function Q* using dynamic programming.
    """

    def __init__(self, env: GridWorldEnv, gamma: float = 0.95, epsilon: float = 1e-4):
        """
        Initialize Q-Iteration solver.

        Args:
            env: GridWorld environment
            gamma: Discount factor
            epsilon: Convergence threshold
        """
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_states = env.grid_size ** 2
        self.n_actions = env.action_space

    def solve(self, max_iterations: int = 1000) -> Tuple[np.ndarray, int]:
        """
        Run Q-iteration until convergence.

        Args:
            max_iterations: Maximum number of iterations

        Returns:
            q_values: Converged Q-function Q(s,a)
            n_iterations: Number of iterations until convergence
        """
        # TODO: Initialize Q-function to zeros (shape: [n_states, n_actions])
        q_values = np.zeros((self.n_states, self.n_actions))

        # TODO: Iterate until convergence:
        #       - For each state-action pair:
        #           - Compute updated Q-value using Bellman equation:
        #             Q(s,a) = sum_s' P(s'|s,a) * [R(s,a,s') + gamma * max_a' Q(s',a')]
        #       - Check convergence: max|Q_new - Q_old| < epsilon
        #       - Update Q-function
        for iteration in range(max_iterations):
            new_q_values = np.zeros((self.n_states, self.n_actions))

            for state in range(self.n_states):
                for action in range(self.n_actions):
                    new_q_values[state, action] = self.bellman_update(state, action, q_values)

            max_diff = np.max(np.abs(new_q_values - q_values))
            if max_diff < self.epsilon:
                return new_q_values, iteration + 1
            
            q_values = new_q_values.copy()

        # TODO: Return final Q-values and iteration count
        return q_values, max_iterations 

        raise NotImplementedError

    def bellman_update(self, state: int, action: int, q_values: np.ndarray) -> float:
        """
        Compute updated Q-value for a state-action pair.

        Args:
            state: State index
            action: Action index
            q_values: Current Q-function

        Returns:
            Updated Q-value for (s,a)
        """
        if self.env.is_terminal(state):
            return 0.0

        # TODO: Get transition probabilities P(s'|s,a)
        transitions = self.env.get_transition_prob(state, action)

        # TODO: For each possible next state:
        #       - Get reward R(s,a,s')
        #       - Get max Q-value for next state: max_a' Q(s',a')
        #       - Accumulate: prob * [reward + gamma * max_q_next]
        q_value = 0.0
        for next_state, prob in transitions.items():
            reward = self.env.get_reward(state, action, next_state)
            max_q_next = np.max(q_values[next_state, :])
            q_value += prob * (reward + self.gamma * max_q_next)

        # TODO: Return updated Q-value
        return q_value

        raise NotImplementedError

    def extract_policy(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract optimal policy from Q-function.

        Args:
            q_values: Optimal Q-function

        Returns:
            policy: Array of optimal actions for each state
        """
        policy = np.zeros(self.n_states, dtype=int)

        # TODO: For each state:
        #       - Select action with maximum Q-value: argmax_a Q(s,a)
        for state in range(self.n_states):
            policy[state] = np.argmax(q_values[state, :])
        
        # TODO: Return policy array
        return policy

        raise NotImplementedError

    def extract_values(self, q_values: np.ndarray) -> np.ndarray:
        """
        Extract value function from Q-function.

        Args:
            q_values: Q-function

        Returns:
            values: State value function V(s) = max_a Q(s,a)
        """
        values = np.zeros(self.n_states)

        # TODO: For each state:
        #       - Compute V(s) = max_a Q(s,a)
        for state in range(self.n_states):
            values[state] = np.max(q_values[state, :])

        # TODO: Return value function
        return values

        raise NotImplementedError

    def compute_bellman_error(self, q_values: np.ndarray) -> float:
        """
        Compute Bellman error for current Q-function.

        Args:
            q_values: Current Q-function

        Returns:
            Maximum Bellman error across all state-action pairs
        """
        max_error = 0.0
        
        # TODO: For each state-action pair:
        #       - Compute updated Q-value using Bellman update
        #       - Calculate absolute difference from current Q-value
        for state in range(self.n_states):
            for action in range(self.n_actions):
                update_q = self.bellman_update(state, action, q_values)
                error = abs(q_values[state, action] - update_q)
                max_error = max(max_error, error)

        # TODO: Return maximum error
        return max_error

        raise NotImplementedError