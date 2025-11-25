"""
Multi-agent gridworld environment with partial observations and communication.
"""

import numpy as np
from typing import Tuple, Optional, List


class MultiAgentEnv:
    """
    Two-agent cooperative gridworld with partial observations.

    Agents must coordinate to simultaneously reach a target cell.
    Each agent observes a 3x3 local patch and exchanges communication signals.
    """

    def __init__(self, grid_size: Tuple[int, int] = (10, 10), obs_window: int = 3,
                 max_steps: int = 50, seed: Optional[int] = None):
        """
        Initialize multi-agent environment.

        Args:
            grid_size: Tuple defining grid dimensions (default 10x10)
            obs_window: Size of local observation window (must be odd, default 3)
            max_steps: Maximum steps per episode
            seed: Random seed for reproducibility
        """
        self.grid_size = grid_size
        self.obs_window = obs_window
        self.max_steps = max_steps

        if seed is not None:
            np.random.seed(seed)

        # Initialize grid components
        self._initialize_grid()

        # Agent state
        self.agent_positions = [None, None]
        self.comm_signals = [0.0, 0.0]
        self.step_count = 0

    def _initialize_grid(self) -> None:
        """
        Create grid with obstacles and target.

        Grid values:
        - 0: Free cell
        - 1: Obstacle
        - 2: Target
        """
        # TODO: Create empty grid of size grid_size
        self.grid = np.zeros(self.grid_size, dtype=np.int32)
        
        # TODO: Randomly place up to 6 obstacles (avoiding corners)
        num_obstacles = np.random.randint(0, 7)
        free_cells = []
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                # avoid corners
                if not ((i == 0 and j == 0) or 
                        (i == 0 and j == self.grid_size[1] - 1) or
                        (i == self.grid_size[0] - 1 and j == 0) or
                        (i == self.grid_size[0] - 1 and j == self.grid_size[1] - 1)):
                    free_cells.append((i, j))

        # place obstacles
        obstacle_positions = np.random.choice(len(free_cells), size=num_obstacles, replace=False)
        for idx in obstacle_positions:
            pos = free_cells[idx]
            self.grid[pos[0], pos[1]] = 1

        # TODO: Randomly place exactly 1 target cell
        # TODO: Store grid as self.grid
        # find free cells
        target_candidates = []
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                if self.grid[i, j] == 0:
                    target_candidates.append((i, j))

        if len(target_candidates) > 0:
            target_pos = target_candidates[np.random.randint(len(target_candidates))]
            self.grid[target_pos[0], target_pos[1]] = 2

        # raise NotImplementedError

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Reset environment to initial state.

        Returns:
            obs_A: Observation for Agent A (11-dimensional vector)
            obs_B: Observation for Agent B (11-dimensional vector)

        Observation format:
        - Elements 0-8: Flattened 3x3 grid patch (row-major order)
        - Element 9: Communication signal from other agent
        - Element 10: Normalized L2 distance between agents
        """
        # TODO: Reset step counter
        self.step_count = 0

        # reinitialize grid
        self._initialize_grid()

        # TODO: Randomly place both agents on free cells (not obstacles or target)
        free_cells = self._find_free_cells()
        if len(free_cells) < 2:
            raise ValueError("Not enough free cells to place both agents")

        # sample two distinct positions for agents
        agent_positions = np.random.choice(len(free_cells), size=2, replace=False)
        self.agent_positions[0] = free_cells[agent_positions[0]]
        self.agent_positions[1] = free_cells[agent_positions[1]]

        # TODO: Initialize communication signals to 0.0
        self.comm_signals = [0.0, 0.0]

        # TODO: Generate observations for both agents
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)

        # TODO: Return (obs_A, obs_B)
        return (obs_A, obs_B)

        # raise NotImplementedError

    def step(self, action_A: int, action_B: int, comm_A: float, comm_B: float) -> \
            Tuple[Tuple[np.ndarray, np.ndarray], float, bool]:
        """
        Execute one environment step.

        Args:
            action_A: Agent A's movement action (0:Up, 1:Down, 2:Left, 3:Right, 4:Stay)
            action_B: Agent B's movement action
            comm_A: Communication signal from Agent A to B
            comm_B: Communication signal from Agent B to A

        Returns:
            observations: Tuple of (obs_A, obs_B), each 11-dimensional
            reward: +10 if both agents at target, +2 if one agent at target, -0.1 per step
            done: True if both agents at target or max steps reached
        """
        # TODO: Update agent positions based on actions
        #       - Check boundaries and obstacles
        #       - Invalid moves result in no position change
        new_pos_A = self._apply_action(self.agent_positions[0], action_A)
        new_pos_B = self._apply_action(self.agent_positions[1], action_B)

        if self._is_valid_position(new_pos_A):
            self.agent_positions[0] = new_pos_A
        if self._is_valid_position(new_pos_B):
            self.agent_positions[1] = new_pos_B

        # TODO: Store new communication signals for next observation
        self.comm_signals[0] = np.clip(comm_A, 0.0, 1.0)
        self.comm_signals[1] = np.clip(comm_B, 0.0, 1.0)

        # update step count first
        self.step_count += 1
        
        # TODO: Check reward condition (both agents at target)
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]
        at_target_A = self.grid[pos_A[0], pos_A[1]] == 2
        at_target_B = self.grid[pos_B[0], pos_B[1]] == 2

        if at_target_A and at_target_B:
            reward = 10.0
            done = True
        elif at_target_A or at_target_B:
            reward = 2.0
            done = False
        else:
            reward = -0.1
            done = False

        # TODO: Update step count and check termination
        
        if self.step_count >= self.max_steps:
            done = True

        # TODO: Generate new observations with updated comm signals
        obs_A = self._get_observation(0)
        obs_B = self._get_observation(1)

        # TODO: Return ((obs_A, obs_B), reward, done)
        return ((obs_A, obs_B), reward, done)

        # raise NotImplementedError

    def _get_observation(self, agent_idx: int) -> np.ndarray:
        """
        Extract local observation for an agent.

        Args:
            agent_idx: Agent index (0 for A, 1 for B)

        Returns:
            observation: 10-dimensional vector
        """
        # TODO: Get agent position
        agent_pos = self.agent_positions[agent_idx]
        row, col = agent_pos

        # TODO: Extract 3x3 patch centered on agent
        #       - Cells outside grid should be -1
        #       - Use grid values (0: free, 1: obstacle, 2: target)
        patch = np.zeros((self.obs_window, self.obs_window), dtype=np.float32)
        half_window = self.obs_window // 2

        for i in range(self.obs_window):
            for j in range(self.obs_window):
                patch_row = row + i - half_window
                patch_col = col + j - half_window

                if (patch_row < 0 or patch_row >= self.grid_size[0] or
                    patch_col < 0 or patch_col >= self.grid_size[1]):
                    patch[i, j] = -1.0
                else:
                    patch[i, j] = float(self.grid[patch_row, patch_col])

        # TODO: Flatten patch to 9 elements
        patch_flat = patch.flatten()

        # TODO: Append communication signal from other agent
        other_agent_idx = 1 - agent_idx
        comm_signal = self.comm_signals[other_agent_idx]

        # Calculate normalized distance between agents
        pos_A = np.array(self.agent_positions[0], dtype=np.float32)
        pos_B = np.array(self.agent_positions[1], dtype=np.float32)
        distance = np.linalg.norm(pos_A - pos_B)
        max_distance = np.sqrt(self.grid_size[0]**2 + self.grid_size[1]**2)
        normalized_distance = distance / max_distance if max_distance > 0 else 0.0

        # TODO: Return 11-dimensional observation (including distance)
        observation = np.concatenate([
            patch_flat,  # 9 elements
            np.array([comm_signal], dtype=np.float32),  # 1 element
            np.array([normalized_distance], dtype=np.float32)  # 1 element
        ])

        return observation.astype(np.float32)
        # raise NotImplementedError

    def _is_valid_position(self, pos: Tuple[int, int]) -> bool:
        """
        Check if position is valid (in bounds and not obstacle).

        Args:
            pos: (row, col) position

        Returns:
            True if valid position
        """
        # TODO: Check if position is within grid bounds
        row, col = pos
        if row < 0 or row >= self.grid_size[0] or col < 0 or col >= self.grid_size[1]:
            return False
        # TODO: Check if position is not an obstacle (grid value != 1)
        if self.grid[row, col] == 1:
            return False
        
        return True

        # raise NotImplementedError

    def _apply_action(self, pos: Tuple[int, int], action: int) -> Tuple[int, int]:
        """
        Apply movement action to position.

        Args:
            pos: Current position (row, col)
            action: Movement action (0-4)

        Returns:
            new_pos: Updated position (stays same if invalid)
        """
        # TODO: Map action to position delta
        #       0: Up (-1, 0)
        #       1: Down (+1, 0)
        #       2: Left (0, -1)
        #       3: Right (0, +1)
        #       4: Stay (0, 0)
        row, col = pos
        action_deltas = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1),
            4: (0, 0),
        }

        # TODO: Calculate new position
        delta_row, delta_col = action_deltas[action]
        new_pos = (row + delta_row, col + delta_col)
        
        # TODO: Return new position if valid, else return original position
        if self._is_valid_position(new_pos):
            return new_pos
        else:
            return pos

        # raise NotImplementedError

    def _find_free_cells(self) -> List[Tuple[int, int]]:
        """
        Find all free cells in the grid.

        Returns:
            List of (row, col) positions that are free
        """
        # TODO: Iterate through grid
        free_cells = []

        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                # TODO: Collect positions where grid value is 0 (free)
                if self.grid[i, j] == 0:
                    free_cells.append((i, j))
        
        # TODO: Return list of free positions
        return free_cells

        # raise NotImplementedError

    def render(self) -> None:
        """
        Render current environment state.
        """
        # TODO: Create visual representation of grid
        display_grid = np.zeros((self.grid_size[0], self.grid_size[1]), dtype=object)

        # TODO: Show target (T)
        # TODO: Show obstacles (X)
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                if self.grid[i, j] == 1:
                    # obstacle
                    display_grid[i, j] = 'X'
                elif self.grid[i, j] == 2:
                    # target
                    display_grid[i, j] = 'T'
                else:
                    # free cell
                    display_grid[i, j] = '.'
        
        # TODO: Show agent positions (A, B)
        pos_A = self.agent_positions[0]
        pos_B = self.agent_positions[1]
        
        if display_grid[pos_A[0], pos_A[1]] == '.':
            display_grid[pos_A[0], pos_A[1]] = 'A'
        elif display_grid[pos_A[0], pos_A[1]] == 'T':
            display_grid[pos_A[0], pos_A[1]] = 'A@T'
        
        if display_grid[pos_B[0], pos_B[1]] == '.':
            display_grid[pos_B[0], pos_B[1]] = 'B'
        elif display_grid[pos_B[0], pos_B[1]] == 'T':
            display_grid[pos_B[0], pos_B[1]] = 'B@T'

        
        # TODO: Display current communication values
        print("\n" + "=" * (self.grid_size[1] * 3))
        for i in range(self.grid_size[0]):
            row_str = " ".join(str(display_grid[i, j]) for j in range(self.grid_size[1]))
            print(row_str)
        print("=" * (self.grid_size[1] * 3))
        
        print(f"Comm A->B: {self.comm_signals[0]:.3f}, Comm B->A: {self.comm_signals[1]:.3f}")
        print(f"Step: {self.step_count}/{self.max_steps}")

        # raise NotImplementedError