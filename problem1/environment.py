"""
Stochastic gridworld environment for reinforcement learning.
"""

from time import sleep
import numpy as np
from typing import Tuple, List, Optional, Dict


class GridWorldEnv:
    """
    5x5 Stochastic GridWorld Environment.

    The agent navigates a grid with stochastic transitions:
    - 0.8 probability of moving in the intended direction
    - 0.1 probability of drifting left (perpendicular)
    - 0.1 probability of drifting right (perpendicular)

    Grid layout:
    - Start: (0, 0)
    - Goal: (4, 4)
    - Obstacles: (2, 2), (1, 3)
    - Penalties: (3, 1), (0, 3)
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize gridworld environment.

        Args:
            seed: Random seed for reproducibility
        """
        self.grid_size = 5
        self.max_steps = 50

        # Define special cells
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

        # Rewards
        self.goal_reward = 10.0
        self.penalty_reward = -5.0
        self.step_cost = -0.1

        # Transition probabilities
        self.prob_intended = 0.8
        self.prob_drift = 0.1

        # Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT
        self.action_space = 4
        self.action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']

        if seed is not None:
            np.random.seed(seed)

        self.reset()

    def reset(self) -> int:
        """
        Reset environment to initial state.

        Returns:
            state: Initial state index
        """
        # TODO: Initialize agent position to start_pos
        self.current_position = self.start_pos
        # TODO: Reset step counter
        self.step_count = 0
        # TODO: Set done flag to False
        self.done = False
        # TODO: Return state index (use _pos_to_state)
        return self._pos_to_state(self.current_position)

        raise NotImplementedError

    def step(self, action: int) -> Tuple[int, float, bool, Dict]:
        """
        Execute action in environment.

        Args:
            action: Action index (0-3)

        Returns:
            next_state: Next state index
            reward: Reward received
            done: Whether episode terminated
            info: Additional information
        """
        # TODO: Check if episode already done
        if self.done:
            return self._pos_to_state(self.current_position), 0.0, True, {}
        
        # TODO: Get next position based on stochastic transitions
        next_positions = self.__get_next_positions(self.current_position, action)

        # TODO: Calculate reward (use _calculate_reward helper)
        probs = [p for _, p in next_positions]
        positions = [pos for pos, _ in next_positions]
        next_pos = positions[np.random.choice(len(positions), p=probs)]
        reward = self._calculate_reward(next_pos)
        
        # TODO: Update position and step count
        self.current_position = next_pos
        self.step_count += 1

        # TODO: Check termination conditions
        next_state = self._pos_to_state(next_pos)
        if self.is_terminal(next_state) or self.step_count >= self.max_steps:
            self.done = True

        info = {'position': next_pos, 'step': self.step_count}

        # TODO: Return (next_state, reward, done, info)
        return next_state, reward, self.done, info

        raise NotImplementedError

    def get_transition_prob(self, state: int, action: int) -> Dict[int, float]:
        """
        Get transition probabilities P(s'|s,a).

        Args:
            state: Current state index
            action: Action index

        Returns:
            Dictionary mapping next_state -> probability
        """
        # TODO: Convert state to position
        pos = self._state_to_pos(state)
        next_positions = self._get_next_positions(pos, action)

        # TODO: For given action, compute all possible next positions
        #       considering stochastic transitions
        prob_dict = {}
        for next_pos, prob in next_positions:
            # TODO: Handle boundary and obstacle collisions
            if not self._is_valid_pos(next_pos):
                next_state = state
            else:
                next_state = self._pos_to_state(next_pos)
            
            prob_dict[next_state] = prob_dict.get(next_state, 0.0) + prob
        
        
        # TODO: Return probability distribution over next states
        return prob_dict

        raise NotImplementedError

    def get_reward(self, state: int, action: int, next_state: int) -> float:
        """
        Get reward for transition.

        Args:
            state: Current state index
            action: Action taken
            next_state: Resulting state

        Returns:
            Reward value
        """
        # TODO: Convert next_state to position
        next_pos = self._state_to_pos(state)

        # TODO: Check if goal reached (+10)
        if next_pos == self.goal_pos:
            return self.goal_reward
        # TODO: Check if penalty cell (-5)
        elif next_pos in self.penalties:
            return self.penalty_reward
        # TODO: Otherwise return step cost (-0.1)
        else:
            return self.step_cost

        raise NotImplementedError

    def is_terminal(self, state: int) -> bool:
        """
        Check if state is terminal.

        Args:
            state: State index

        Returns:
            True if terminal state
        """
        # TODO: Convert state to position
        pos = self._state_to_pos(state)
        # TODO: Return True if position equals goal_pos
        return pos == self.goal_pos

        raise NotImplementedError

    def _pos_to_state(self, pos: Tuple[int, int]) -> int:
        """
        Convert grid position to state index.

        Args:
            pos: (row, col) position

        Returns:
            State index (0-24)
        """
        # TODO: Convert 2D position to 1D state index
        # State = row * grid_size + col
        row, col = pos
        return row * self.grid_size + col

        raise NotImplementedError

    def _state_to_pos(self, state: int) -> Tuple[int, int]:
        """
        Convert state index to grid position.

        Args:
            state: State index

        Returns:
            (row, col) position
        """
        # TODO: Convert 1D state index to 2D position
        # row = state // grid_size
        # col = state % grid_size
        row = state // self.grid_size
        col = state % self.grid_size
        return row, col

        raise NotImplementedError

    def _is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        # TODO: Check if position is within grid bounds
        row, col = pos
        if row < 0 or row >= self.grid_size or col < 0 or col >= self.grid_size:
            return False
        # TODO: Check if position is not an obstacle
        if pos in self.obstacles:
            return False
        return True

        raise NotImplementedError

    def _get_next_positions(self, pos: Tuple[int, int], action: int) -> List[Tuple[Tuple[int, int], float]]:
        """
        Get possible next positions and probabilities for stochastic transition.

        Args:
            pos: Current position
            action: Action to take

        Returns:
            List of (next_position, probability) tuples
        """
        # TODO: Define action effects (deltas for UP, RIGHT, DOWN, LEFT)
        action_deltas = [(-1, 0), (0, 1), (1, 0), (0, -1)]

        # TODO: Get intended direction and perpendicular directions
        intended_delta = action_deltas[action]
        drift_map = {
            0: (3, 1),
            1: (0, 2),
            2: (1, 3),
            3: (2, 0),
        }
        left_action, right_action = drift_map[action]
        left_delta = action_deltas[left_action]
        right_delta = action_deltas[right_action]

        results = []
        row, col = pos

        # TODO: For each possible outcome (intended, drift left, drift right):
        #       - Calculate next position
        #       - If invalid, stay in current position
        #       - Add (position, probability) to list
        
        # intended direction with probability 0.8
        intended_pos = (row + intended_delta[0], col + intended_delta[1])
        if self._is_valid_pos(intended_pos):
            results.append((intended_pos, self.prob_intended))
        else:
            results.append((pos, self.prob_intended))

        # drift left and right with probability 0.1 respectively
        left_pos = (row + left_delta[0], col + left_delta[1])
        if self._is_valid_pos(left_pos):
            results.append((left_pos, self.prob_drift))
        else:
            results.append((pos, self.prob_drift))
        
        right_pos = (row + right_delta[0], col + right_delta[1])
        if self._is_valid_pos(right_pos):
            results.append((right_pos, self.prob_drift))
        else:
            results.append((pos, self.prob_drift))

        # TODO: Merge probabilities for same positions
        merged = {}
        for next_pos, prob in results:
            merged[next_pos] = merged.get(next_pos, 0.0) + prob

        return [(pos, prob) for pos, prob in merged.items()]
        
        raise NotImplementedError

    def _calculate_reward(self, pos: Tuple[int, int]) -> float:
        """
        Calculate reward for entering a position.

        Args:
            pos: Position entered

        Returns:
            Reward value
        """
        # TODO: Check if position is goal (+10)
        if pos == self.goal_pos:
            return self.goal_reward
        # TODO: Check if position is penalty (-5)
        if pos in self.penalties:
            return self.penalty_reward
        # TODO: Otherwise return step cost (-0.1)
        return self.step_cost

        raise NotImplementedError

    def render(self, value_function: Optional[np.ndarray] = None) -> None:
        """
        Render current state of environment.

        Args:
            value_function: Optional value function to display
        """
        # TODO: Create visual representation of grid
        grid = np.zeros((self.grid_size, self.grid_size))

        # TODO: Mark current position, goal, obstacles, penalties
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                pos = (i, j)
                if pos == self.goal_pos:
                    grid[i, j] = self.goal_reward
                elif pos in self.penalties:
                    grid[i, j] = self.penalty_reward
                elif pos in self.obstacles:
                    grid[i, j] = -1
                elif value_function is not None:
                    state = self._pos_to_state(pos)
                    grid[i, j] = value_function[state]
        # TODO: If value_function provided, show as heatmap
        if value_function is not None:
            grid = np.reshape(grid, (self.grid_size, self.grid_size))
            print('\nGrid:')
            print(grid)
            if self.current_position is not None:
                print(f'\nCurrent position: {self.current_position}')
        return
        raise NotImplementedError