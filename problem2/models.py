"""
Neural network models for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AgentDQN(nn.Module):
    """
    Deep Q-Network for agent with communication capability.

    Network processes observations and outputs both Q-values and communication signal.
    """

    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize DQN with dual outputs.

        Args:
            input_dim: Dimension of input observation (default 10)
            hidden_dim: Number of hidden units
            num_actions: Number of discrete actions (default 5)
        """
        super(AgentDQN, self).__init__()

        # TODO: Define network layers
        #       - Input layer: input_dim -> hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # W1 and b1
        
        # Action head: Q(s, a) = W_action · h + b_action
        self.action_head = nn.Linear(hidden_dim, num_actions)
        
        # Communication head: c_out = σ(W_comm · h + b_comm)
        self.comm_head = nn.Linear(hidden_dim, 1)


    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through network.

        Args:
            x: Input tensor of shape [batch_size, input_dim]

        Returns:
            action_values: Q-values for each action [batch_size, num_actions]
            comm_signal: Communication signal in [0,1] [batch_size, 1]
        """
        # h = ReLU(W1 · [obs, comm_in] + b1)
        h = F.relu(self.fc1(x))
        
        # Q(s, a) = W_action · h + b_action
        action_values = self.action_head(h)
        
        # c_out = σ(W_comm · h + b_comm)
        comm_signal = torch.sigmoid(self.comm_head(h))
        
        return action_values, comm_signal


class DuelingDQN(nn.Module):
    """
    Dueling DQN architecture for improved value estimation.

    Separates value and advantage streams for better learning.
    """

    def __init__(self, input_dim: int = 10, hidden_dim: int = 64, num_actions: int = 5):
        """
        Initialize Dueling DQN.

        Args:
            input_dim: Dimension of input observation
            hidden_dim: Number of hidden units
            num_actions: Number of discrete actions
        """
        super(DuelingDQN, self).__init__()

        # TODO: Define shared feature layers
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # TODO: Define value stream (outputs single value)
        self.value_stream = nn.Linear(hidden_dim, 1)

        # TODO: Define advantage stream (outputs advantages for each action)
        self.advantage_stream = nn.Linear(hidden_dim, num_actions)

        # TODO: Define communication head
        self.comm_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with dueling architecture.

        Args:
            x: Input tensor [batch_size, input_dim]

        Returns:
            q_values: Combined Q-values [batch_size, num_actions]
            comm_signal: Communication signal in [0,1] [batch_size, 1]
        """
        # TODO: Compute shared features
        shared = self.shared_layers(x)

        # TODO: Compute state value V(s)
        V = self.value_stream(shared)

        # TODO: Compute advantages A(s,a)
        A = self.advantage_stream(shared)

        # TODO: Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        Q = V + (A - A.mean(dim=1, keepdim=True))

        # TODO: Compute communication signal
        comm_signal = self.comm_head(shared)

        # TODO: Apply sigmoid to bound communication in [0,1]
        comm_signal = torch.sigmoid(comm_signal)

        # TODO: Return (q_values, comm_signal)
        return Q, comm_signal