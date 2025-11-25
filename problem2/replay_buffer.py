"""
Experience replay buffer for multi-agent DQN training.
"""

import numpy as np
import random
from typing import Tuple, List, Optional
from collections import deque


class ReplayBuffer:
    """
    Experience replay buffer for storing and sampling transitions.

    Stores joint experiences from both agents for coordinated learning.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store a transition in the buffer.

        Args:
            state_A: Agent A's observation
            state_B: Agent B's observation
            action_A: Agent A's action
            action_B: Agent B's action
            comm_A: Communication from A to B
            comm_B: Communication from B to A
            reward: Shared reward
            next_state_A: Agent A's next observation
            next_state_B: Agent B's next observation
            done: Whether episode terminated
        """
        # TODO: Create transition tuple
        transition = (state_A, state_B, action_A, action_B, comm_A, comm_B, reward, next_state_A, next_state_B, done)
        
        # TODO: Add to buffer (automatic removal of oldest if at capacity)
        self.buffer.append(transition)

        # raise NotImplementedError

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Batch of transitions as separate arrays for each component
        """
        # TODO: Sample batch_size transitions randomly
        indices = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]

        # TODO: Separate components into individual arrays
        state_A_batch = np.array([t[0] for t in batch], dtype=np.float32)
        state_B_batch = np.array([t[1] for t in batch], dtype=np.float32)
        action_A_batch = np.array([t[2] for t in batch], dtype=np.int64)
        action_B_batch = np.array([t[3] for t in batch], dtype=np.int64)
        comm_A_batch = np.array([t[4] for t in batch], dtype=np.float32)
        comm_B_batch = np.array([t[5] for t in batch], dtype=np.float32)
        reward_batch = np.array([t[6] for t in batch], dtype=np.float32)
        next_state_A_batch = np.array([t[7] for t in batch], dtype=np.float32)
        next_state_B_batch = np.array([t[8] for t in batch], dtype=np.float32)
        done_batch = np.array([t[9] for t in batch], dtype=np.bool_)

        return (state_A_batch, state_B_batch, action_A_batch, action_B_batch, comm_A_batch, comm_B_batch, reward_batch, next_state_A_batch, next_state_B_batch, done_batch)
        # raise NotImplementedError

    def __len__(self) -> int:
        """
        Get current size of buffer.

        Returns:
            Number of transitions in buffer
        """
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized experience replay for importance sampling.

    Samples transitions based on TD-error magnitude.
    """

    def __init__(self, capacity: int = 10000, alpha: float = 0.6,
                 beta_start: float = 0.4, beta_steps: int = 100000,
                 seed: Optional[int] = None):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum number of transitions
            alpha: Prioritization exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_steps: Steps to anneal beta to 1.0
            seed: Random seed
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.frame = 1

        # TODO: Initialize data storage
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0
        self.position = 0
        
        # TODO: Initialize priority tree (sum-tree or similar)
        # Use a simple array-based approach for sum-tree
        self.tree_size = 1
        while self.tree_size < capacity:
            self.tree_size *= 2
        self.sum_tree = np.zeros(2 * self.tree_size - 1, dtype=np.float32)
        
        # TODO: Set random seed if provided
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)


        # raise NotImplementedError

    def push(self, state_A: np.ndarray, state_B: np.ndarray,
             action_A: int, action_B: int,
             comm_A: float, comm_B: float,
             reward: float,
             next_state_A: np.ndarray, next_state_B: np.ndarray,
             done: bool) -> None:
        """
        Store transition with maximum priority.

        New transitions get maximum priority to ensure they're sampled at least once.
        """
        # TODO: Store transition
        transition = (state_A, state_B, action_A, action_B, comm_A, comm_B,
                     reward, next_state_A, next_state_B, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition
        
        # TODO: Assign maximum priority to new transition
        priority = self.max_priority
        self._update_priority(self.position, priority)
        self.position = (self.position + 1) % self.capacity
    #   raise NotImplementedError

    def _update_priority(self, idx: int, priority: float) -> None:
        """Update priority in sum tree."""
        priority = max(priority, 1e-6)  # Avoid zero priority
        tree_idx = idx + self.tree_size - 1
        change = priority - self.sum_tree[tree_idx]
        self.sum_tree[tree_idx] = priority
        self.priorities[idx] = priority
        
        # Propagate change up the tree
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.sum_tree[tree_idx] += change

    def _sample_idx(self) -> int:
        """Sample index based on priorities."""
        if len(self.buffer) == 0:
            return 0
        
        value = np.random.random() * self.sum_tree[0]
        idx = 0
        
        while idx < self.tree_size - 1:
            left = 2 * idx + 1
            if value <= self.sum_tree[left]:
                idx = left
            else:
                value -= self.sum_tree[left]
                idx = left + 1
        
        sampled_idx = idx - (self.tree_size - 1)
        
        # Ensure index is within valid range
        return max(0, min(sampled_idx, len(self.buffer) - 1))

    def sample(self, batch_size: int) -> Tuple:
        """
        Sample batch with prioritization.

        Returns:
            transitions: Batch of transitions
            weights: Importance sampling weights
            indices: Indices for updating priorities
        """
        # TODO: Update beta based on schedule
        self.beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * 
                       (self.frame / self.beta_steps))
        self.frame += 1
        
        # TODO: Sample transitions based on priorities
        indices = []
        weights = []
        
        for _ in range(batch_size):
            idx = self._sample_idx()
            indices.append(idx)
            
            # Calculate importance sampling weight
            priority = self.priorities[idx]
            prob = priority / (self.sum_tree[0] + 1e-6)
            weight = (len(self.buffer) * prob) ** (-self.beta)
            weights.append(weight)
        
        # Normalize weights
        weights = np.array(weights, dtype=np.float32)
        weights = weights / (weights.max() + 1e-6)
        
        # Get transitions
        batch = [self.buffer[idx] for idx in indices]
        
        # Separate components into individual arrays
        state_A_batch = np.array([t[0] for t in batch], dtype=np.float32)
        state_B_batch = np.array([t[1] for t in batch], dtype=np.float32)
        action_A_batch = np.array([t[2] for t in batch], dtype=np.int64)
        action_B_batch = np.array([t[3] for t in batch], dtype=np.int64)
        comm_A_batch = np.array([t[4] for t in batch], dtype=np.float32)
        comm_B_batch = np.array([t[5] for t in batch], dtype=np.float32)
        reward_batch = np.array([t[6] for t in batch], dtype=np.float32)
        next_state_A_batch = np.array([t[7] for t in batch], dtype=np.float32)
        next_state_B_batch = np.array([t[8] for t in batch], dtype=np.float32)
        done_batch = np.array([t[9] for t in batch], dtype=np.bool_)
        
        transitions = (state_A_batch, state_B_batch, action_A_batch, action_B_batch,
                      comm_A_batch, comm_B_batch, reward_batch,
                      next_state_A_batch, next_state_B_batch, done_batch)
        
        # TODO: Return transitions, weights, and indices
        return transitions, weights, indices

    def update_priorities(self, indices: List[int], priorities: np.ndarray) -> None:
        """
        Update priorities for sampled transitions.

        Args:
            indices: Indices of transitions to update
            priorities: New priority values (typically TD-errors)
        """
        # TODO: Update priorities for given indices
        # TODO: Apply alpha exponent for prioritization
        for idx, priority in zip(indices, priorities):
            # Apply alpha exponent
            priority_alpha = (abs(priority) + 1e-6) ** self.alpha
            self._update_priority(idx, priority_alpha)
            self.max_priority = max(self.max_priority, priority_alpha)
    
    def __len__(self) -> int:
        """Get current size of buffer."""
        return len(self.buffer)