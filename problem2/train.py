"""
Training script for multi-agent DQN with communication.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import argparse
import json
import os
from typing import Tuple, Optional
from multi_agent_env import MultiAgentEnv
from models import AgentDQN
from replay_buffer import ReplayBuffer


def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    """
    Apply masking to observation based on ablation mode.

    Args:
        obs: 11-dimensional observation vector
        mode: One of 'independent', 'comm', 'full'

    Returns:
        Masked observation
    """
    # TODO: Implement masking logic
    # 'independent': Set elements 9 and 10 to zero
    # 'comm': Set element 10 to zero
    # 'full': No masking
    masked_obs = obs.copy()
    
    if mode == 'independent':
        # 'independent': Set elements 9 and 10 to zero
        masked_obs[9] = 0.0
        masked_obs[10] = 0.0
    elif mode == 'comm':
        # 'comm': Set element 10 to zero
        masked_obs[10] = 0.0
    # 'full': No masking (do nothing)
    
    return masked_obs

    # raise NotImplementedError


class MultiAgentTrainer:
    """
    Trainer for multi-agent DQN system.

    Handles training loop, exploration, and network updates.
    """

    def __init__(self, env: MultiAgentEnv, args):
        """
        Initialize trainer.

        Args:
            env: Multi-agent environment
            args: Training arguments
        """
        self.env = env
        self.args = args

        # Use CPU for small networks
        self.device = torch.device("cpu")

        # TODO: Initialize networks for both agents (remember to .to(self.device))
        input_dim = 11  # Always use 11-dim, masking will handle different scenarios
        self.network_A = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        self.network_B = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        
        # TODO: Initialize target networks (if using)
        self.target_network_A = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        self.target_network_B = AgentDQN(input_dim=input_dim, hidden_dim=args.hidden_dim, num_actions=5).to(self.device)
        
        # Copy weights to target networks
        self.target_network_A.load_state_dict(self.network_A.state_dict())
        self.target_network_B.load_state_dict(self.network_B.state_dict())
        
        # TODO: Initialize optimizers
        self.optimizer_A = optim.Adam(self.network_A.parameters(), lr=args.lr)
        self.optimizer_B = optim.Adam(self.network_B.parameters(), lr=args.lr)
        
        # TODO: Initialize replay buffer
        self.replay_buffer = ReplayBuffer(capacity=50000, seed=args.seed)
        
        # TODO: Initialize epsilon for exploration
        self.epsilon = args.epsilon_start


    def select_action(self, state: np.ndarray, network: nn.Module,
                      epsilon: float) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Agent observation (11-dimensional, may need masking)
            network: Agent's DQN
            epsilon: Exploration probability

        Returns:
            action: Selected action
            comm_signal: Communication signal
        """
        # TODO: Apply observation masking based on self.args.mode
        #       masked_state = apply_observation_mask(state, self.args.mode)
        masked_state = apply_observation_mask(state, self.args.mode)

        # Convert to tensor
        state_tensor = torch.FloatTensor(masked_state).unsqueeze(0).to(self.device)
    
        # TODO: Always get communication signal from network
        with torch.no_grad():
            q_values, comm_signal = network(state_tensor)
            comm_signal_val = comm_signal.item()
        
        # TODO: With probability epsilon, select random action
        if np.random.random() < epsilon:
            action = np.random.randint(0, 5)
        else:
            # TODO: Otherwise, select action with highest Q-value
            action = q_values.argmax().item()
        
        # TODO: Return (action, comm_signal)
        return action, comm_signal_val

    def update_networks(self, batch_size: int) -> float:
        """
        Sample batch and update both agent networks.

        Args:
            batch_size: Size of training batch

        Returns:
            loss: Combined loss value
        """
        if len(self.replay_buffer) < batch_size:
            return 0.0

        # TODO: Sample batch from replay buffer
        batch = self.replay_buffer.sample(batch_size)
        state_A, state_B, action_A, action_B, comm_A, comm_B, reward, next_state_A, next_state_B, done = batch
        
        # TODO: Convert to tensors and move to device
        # state_A_t = torch.FloatTensor(state_A).to(self.device)
        # state_B_t = torch.FloatTensor(state_B).to(self.device)
        action_A_t = torch.LongTensor(action_A).to(self.device)
        action_B_t = torch.LongTensor(action_B).to(self.device)
        reward_t = torch.FloatTensor(reward).to(self.device)
        # next_state_A_t = torch.FloatTensor(next_state_A).to(self.device)
        # next_state_B_t = torch.FloatTensor(next_state_B).to(self.device)
        done_t = torch.BoolTensor(done).to(self.device)

        # Apply masking to states
        masked_state_A = torch.stack([torch.FloatTensor(apply_observation_mask(s, self.args.mode)) for s in state_A]).to(self.device)
        masked_state_B = torch.stack([torch.FloatTensor(apply_observation_mask(s, self.args.mode)) for s in state_B]).to(self.device)
        masked_next_state_A = torch.stack([torch.FloatTensor(apply_observation_mask(s, self.args.mode)) for s in next_state_A]).to(self.device)
        masked_next_state_B = torch.stack([torch.FloatTensor(apply_observation_mask(s, self.args.mode)) for s in next_state_B]).to(self.device)
        
        
        # TODO: Compute Q-values for current states
        q_values_A, _ = self.network_A(masked_state_A)
        q_values_B, _ = self.network_B(masked_state_B)
        q_A = q_values_A.gather(1, action_A_t.unsqueeze(1)).squeeze(1)
        q_B = q_values_B.gather(1, action_B_t.unsqueeze(1)).squeeze(1)
        
        # TODO: Compute target Q-values using target networks
        with torch.no_grad():
            next_q_values_A, _ = self.target_network_A(masked_next_state_A)
            next_q_values_B, _ = self.target_network_B(masked_next_state_B)
            next_q_A = next_q_values_A.max(1)[0]
            next_q_B = next_q_values_B.max(1)[0]
            
            target_q_A = reward_t + (self.args.gamma * next_q_A * ~done_t)
            target_q_B = reward_t + (self.args.gamma * next_q_B * ~done_t)
        
        # TODO: Calculate TD loss for both agents
        loss_A = F.mse_loss(q_A, target_q_A)
        loss_B = F.mse_loss(q_B, target_q_B)
        total_loss = loss_A + loss_B
        
        # TODO: Backpropagate and update networks
        self.optimizer_A.zero_grad()
        self.optimizer_B.zero_grad()
        total_loss.backward()

        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.network_A.parameters(), max_norm=10.0)
        torch.nn.utils.clip_grad_norm_(self.network_B.parameters(), max_norm=10.0)

        self.optimizer_A.step()
        self.optimizer_B.step()

        # TODO: Return combined loss
        return total_loss.item()
        # raise NotImplementedError

    def train_episode(self) -> Tuple[float, bool]:
        """
        Run one training episode.

        Returns:
            episode_reward: Total reward for episode
            success: Whether agents reached target
        """
        # TODO: Reset environment
        obs_A, obs_B = self.env.reset()
        
        # TODO: Initialize episode variables
        episode_reward = 0.0
        success = False
        
        # TODO: Run episode until termination:
        while True:
            # Select actions for both agents
            action_A, comm_A = self.select_action(obs_A, self.network_A, self.epsilon)
            action_B, comm_B = self.select_action(obs_B, self.network_B, self.epsilon)
            
            # Execute actions in environment
            (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)
            
            if reward == 10.0:
                success = True

            # Store transition in replay buffer
            self.replay_buffer.push(obs_A, obs_B, action_A, action_B, comm_A, comm_B,
                                   reward, next_obs_A, next_obs_B, done)
            
            # Update networks if enough samples
            if len(self.replay_buffer) >= self.args.batch_size:
                self.update_networks(self.args.batch_size)
            
            episode_reward += reward
            obs_A, obs_B = next_obs_A, next_obs_B
            
            if done:
                break

        # TODO: Return episode reward and success flag
        return episode_reward, success

        # raise NotImplementedError

    def train(self) -> None:
        """
        Main training loop.
        """
        # TODO: Create results directories
        # Create results directories using os.path.join for cross-platform compatibility
        results_base = os.path.join('results', self.args.mode)
        models_dir = os.path.join(results_base, 'models')
        os.makedirs(results_base, exist_ok=True)
        os.makedirs(models_dir, exist_ok=True)
        
        # TODO: Initialize logging
        training_log = {
            'episodes': [],
            'rewards': [],
            'successes': [],
            'losses': []
        }

        best_success_rate = 0.0

        # TODO: Main training loop:
        for episode in range(self.args.num_episodes):
            # Run episodes
            episode_reward, success = self.train_episode()
            
            # Update epsilon
            self.epsilon = max(self.args.epsilon_end, 
                             self.epsilon * self.args.epsilon_decay)
            
            # Update target networks periodically
            if episode % self.args.target_update == 0:
                self.target_network_A.load_state_dict(self.network_A.state_dict())
                self.target_network_B.load_state_dict(self.network_B.state_dict())
            
            # Log progress
            training_log['episodes'].append(episode)
            training_log['rewards'].append(episode_reward)
            training_log['successes'].append(1 if success else 0)
            
            if episode % 100 == 0:
                recent_success = np.mean(training_log['successes'][-100:])
                recent_reward = np.mean(training_log['rewards'][-100:])
                print(f"Episode {episode}, Epsilon: {self.epsilon:.3f}, "
                      f"Recent Success Rate: {recent_success:.3f}, "
                      f"Recent Avg Reward: {recent_reward:.2f}")
            
            # Save checkpoints
            if episode % self.args.save_freq == 0 and episode > 0:
                checkpoint_path = os.path.join(models_dir, f'checkpoint_{episode}.pth')
                torch.save({
                    'network_A': self.network_A.state_dict(),
                    'network_B': self.network_B.state_dict(),
                    'episode': episode,
                    'epsilon': self.epsilon
                }, checkpoint_path)
                
                # Save TorchScript models
                try:
                    scripted_A = torch.jit.script(self.network_A)
                    scripted_B = torch.jit.script(self.network_B)
                    scripted_A.save(os.path.join(models_dir, f'agent_A_{episode}.pt'))
                    scripted_B.save(os.path.join(models_dir, f'agent_B_{episode}.pt'))
                except Exception as e:
                    print(f"Warning: Could not save TorchScript models: {e}")

        # TODO: Save final models including TorchScript format:
        #       scripted_model = torch.jit.script(self.network_A)
        #       scripted_model.save("dqn_net.pt")
        final_path = os.path.join(models_dir, 'final.pth')
        torch.save({
            'network_A': self.network_A.state_dict(),
            'network_B': self.network_B.state_dict(),
            'episode': self.args.num_episodes,
            'epsilon': self.epsilon
        }, final_path)
        
        try:
            scripted_model_A = torch.jit.script(self.network_A)
            scripted_model_B = torch.jit.script(self.network_B)
            scripted_model_A.save(os.path.join(models_dir, 'agent_A_final.pt'))
            scripted_model_B.save(os.path.join(models_dir, 'agent_B_final.pt'))
        except Exception as e:
            print(f"Warning: Could not save TorchScript models: {e}")
        
        # Save training log
        log_path = os.path.join(results_base, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump(training_log, f, indent=2)


        # raise NotImplementedError

    def evaluate(self, num_episodes: int = 10, eval_epsilon: float = 0.05) -> Tuple[float, float]:
        """
        Evaluate current policy.
        """
        # TODO: Set networks to evaluation mode
        self.network_A.eval()
        self.network_B.eval()
        
        # TODO: Run episodes without exploration
        # TODO: Track rewards and successes
        total_reward = 0.0
        successes = 0
        single_arrivals = 0  # Track single arrivals
        both_arrivals = 0    # Track both arrivals
        
        
        with torch.no_grad():
            for _ in range(num_episodes):
                obs_A, obs_B = self.env.reset()
                episode_reward = 0.0
                episode_success = False  # track the whole episode if it is successful
                
                while True:
                    action_A, comm_A = self.select_action(obs_A, self.network_A, eval_epsilon)
                    action_B, comm_B = self.select_action(obs_B, self.network_B, eval_epsilon)
                    (next_obs_A, next_obs_B), reward, done = self.env.step(action_A, action_B, comm_A, comm_B)
                    
                    episode_reward += reward
                    
                    # Check if this step is successful (both agents reach target)
                    if reward == 10.0:
                        episode_success = True
                        both_arrivals += 1
                    elif reward == 2.0:
                        single_arrivals += 1
                    
                    obs_A, obs_B = next_obs_A, next_obs_B
                    
                    if done:
                        break
                
                # If any step in the episode is successful, count as success
                if episode_success:
                    successes += 1
                
                total_reward += episode_reward
        
        # TODO: Return statistics
        self.network_A.train()
        self.network_B.train()

        print(f"Evaluation Diagnostics:")
        print(f"  Single arrivals: {single_arrivals}")
        print(f"  Both arrivals: {both_arrivals}")
        print(f"  Episodes with success: {successes}/{num_episodes}")
        
        return total_reward / num_episodes, successes / num_episodes


def main():
    """
    Parse arguments and run training.
    """
    parser = argparse.ArgumentParser(description='Train Multi-Agent DQN')

    # Environment parameters
    parser.add_argument('--grid_size', type=int, nargs=2, default=[10, 10],
                       help='Grid dimensions')
    parser.add_argument('--max_steps', type=int, default=50,
                       help='Maximum steps per episode')

    # Training parameters
    parser.add_argument('--num_episodes', type=int, default=5000,
                       help='Number of training episodes')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')

    # Exploration parameters
    parser.add_argument('--epsilon_start', type=float, default=1.0,
                       help='Initial exploration rate')
    parser.add_argument('--epsilon_end', type=float, default=0.05,
                       help='Final exploration rate')
    parser.add_argument('--epsilon_decay', type=float, default=0.995,
                       help='Epsilon decay rate')

    # Network parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Hidden layer size')
    parser.add_argument('--target_update', type=int, default=100,
                       help='Target network update frequency')

    # Ablation study mode
    parser.add_argument('--mode', type=str, default='full',
                       choices=['independent', 'comm', 'full'],
                       help='Information mode: independent (mask comm+dist), '
                            'comm (mask dist only), full (no masking)')

    # Other parameters
    parser.add_argument('--seed', type=int, default=641,
                       help='Random seed')
    parser.add_argument('--save_freq', type=int, default=500,
                       help='Model save frequency')

    args = parser.parse_args()

    # TODO: Set random seeds
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # TODO: Create environment
    env = MultiAgentEnv(grid_size=tuple(args.grid_size), max_steps=args.max_steps, seed=args.seed)
    
    # TODO: Create trainer
    trainer = MultiAgentTrainer(env, args)
    
    # TODO: Run training
    trainer.train()
    
    # TODO: Final evaluation
    final_epsilon = trainer.epsilon
    mean_reward, success_rate = trainer.evaluate(num_episodes=100, eval_epsilon=final_epsilon)
    print(f"\nFinal Evaluation:")
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Success Rate: {success_rate:.3f}")


    # raise NotImplementedError


if __name__ == '__main__':
    main()