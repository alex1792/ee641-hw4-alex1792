"""
Evaluation script for trained multi-agent models.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import json
import os
import argparse
from multi_agent_env import MultiAgentEnv
from models import AgentDQN

def apply_observation_mask(obs: np.ndarray, mode: str) -> np.ndarray:
    """
    Apply masking to observation based on ablation mode.
    Same as in train.py
    """
    masked_obs = obs.copy()
    if mode == 'independent':
        masked_obs[9] = 0.0
        masked_obs[10] = 0.0
    elif mode == 'comm':
        masked_obs[10] = 0.0
    return masked_obs


class MultiAgentEvaluator:
    """
    Evaluator for analyzing trained multi-agent policies.
    """

    def __init__(self, env: MultiAgentEnv, model_A: nn.Module, model_B: nn.Module, mode: str = 'full'):
        """
        Initialize evaluator.

        Args:
            env: Multi-agent environment
            model_A: Trained model for Agent A
            model_B: Trained model for Agent B
            mode: Observation masking mode
        """
        self.env = env
        self.model_A = model_A
        self.model_B = model_B
        self.mode = mode
        # Use CPU for small networks
        self.device = torch.device("cpu")

        # Move models to device and set to evaluation mode
        self.model_A.to(self.device)
        self.model_B.to(self.device)
        self.model_A.eval()
        self.model_B.eval()

    def run_episode(self, render: bool = False) -> Tuple[float, bool, Dict]:
        """
        Run single evaluation episode.

        Args:
            render: Whether to render environment

        Returns:
            reward: Episode reward
            success: Whether target was reached
            info: Episode statistics
        """
        # TODO: Reset environment
        obs_A, obs_B = self.env.reset()
        
        # TODO: Initialize episode tracking
        episode_reward = 0.0
        step_count = 0
        positions_A = [self.env.agent_positions[0]]
        positions_B = [self.env.agent_positions[1]]
        comm_signals_A = []
        comm_signals_B = []
        
        # TODO: Run episode with greedy policy
        with torch.no_grad():
            while True:
                # Apply masking
                masked_obs_A = apply_observation_mask(obs_A, self.mode)
                masked_obs_B = apply_observation_mask(obs_B, self.mode)
                
                # Get actions and communication signals
                obs_A_t = torch.FloatTensor(masked_obs_A).unsqueeze(0).to(self.device)
                obs_B_t = torch.FloatTensor(masked_obs_B).unsqueeze(0).to(self.device)
                
                q_values_A, comm_A = self.model_A(obs_A_t)
                q_values_B, comm_B = self.model_B(obs_B_t)
                
                action_A = q_values_A.argmax().item()
                action_B = q_values_B.argmax().item()
                comm_A_val = comm_A.item()
                comm_B_val = comm_B.item()
                
        # TODO: Track communication patterns
                comm_signals_A.append(comm_A_val)
                comm_signals_B.append(comm_B_val)
                
                # Execute step
                (next_obs_A, next_obs_B), reward, done = self.env.step(
                    action_A, action_B, comm_A_val, comm_B_val
                )
                
                episode_reward += reward
                step_count += 1
                positions_A.append(self.env.agent_positions[0])
                positions_B.append(self.env.agent_positions[1])
                
                if render:
                    self.env.render()
                
                obs_A, obs_B = next_obs_A, next_obs_B
                
                if done:
                    success = (reward == 10.0)
                    break
        
        # TODO: Return results and statistics
        info = {
            'steps': step_count,
            'positions_A': positions_A,
            'positions_B': positions_B,
            'comm_signals_A': comm_signals_A,
            'comm_signals_B': comm_signals_B,
            'final_reward': reward
        }
        return episode_reward, success, info

    def evaluate_performance(self, num_episodes: int = 100) -> Dict:
        """
        Evaluate overall performance statistics.

        Args:
            num_episodes: Number of evaluation episodes

        Returns:
            Statistics dictionary
        """
        # TODO: Run multiple episodes
        total_reward = 0.0
        successes = 0
        episode_lengths = []
        
        for _ in range(num_episodes):
            reward, success, info = self.run_episode()
            total_reward += reward
            if success:
                successes += 1
            episode_lengths.append(info['steps'])
        
        # TODO: Compute success rate
        success_rate = successes / num_episodes
        avg_reward = total_reward / num_episodes
        
        # TODO: Analyze path lengths
        avg_length = np.mean(episode_lengths)
        std_length = np.std(episode_lengths)
        
        # TODO: Measure coordination efficiency
        # Efficiency = success rate / average steps (when successful)
        successful_lengths = [l for i, l in enumerate(episode_lengths) 
                             if successes > 0 and i < successes]
        if successful_lengths:
            avg_success_length = np.mean(successful_lengths)
            efficiency = success_rate / avg_success_length if avg_success_length > 0 else 0.0
        else:
            avg_success_length = 0.0
            efficiency = 0.0
        
        # TODO: Return comprehensive statistics
        stats = {
            'num_episodes': num_episodes,
            'success_rate': success_rate,
            'avg_reward': avg_reward,
            'avg_episode_length': avg_length,
            'std_episode_length': std_length,
            'avg_success_length': avg_success_length,
            'efficiency': efficiency
        }
        return stats

    def analyze_communication(self, num_episodes: int = 20) -> Dict:
        """
        Analyze emergent communication protocols.

        Returns:
            Communication analysis results
        """
        # TODO: Track communication signals over episodes
        all_comm_A = []
        all_comm_B = []
        
        for _ in range(num_episodes):
            _, _, info = self.run_episode()
            all_comm_A.extend(info['comm_signals_A'])
            all_comm_B.extend(info['comm_signals_B'])
        
        # TODO: Analyze signal patterns (magnitude, variance, correlation)
        comm_A_array = np.array(all_comm_A)
        comm_B_array = np.array(all_comm_B)
        
        analysis = {
            'mean_A': np.mean(comm_A_array),
            'mean_B': np.mean(comm_B_array),
            'std_A': np.std(comm_A_array),
            'std_B': np.std(comm_B_array),
            'min_A': np.min(comm_A_array),
            'max_A': np.max(comm_A_array),
            'min_B': np.min(comm_B_array),
            'max_B': np.max(comm_B_array),
        }
        
        # TODO: Identify communication strategies
        # Correlation between agents' signals
        if len(comm_A_array) == len(comm_B_array) and len(comm_A_array) > 1:
            correlation = np.corrcoef(comm_A_array, comm_B_array)[0, 1]
            analysis['correlation'] = correlation
        else:
            analysis['correlation'] = 0.0
        
        # TODO: Return analysis results
        return analysis

    def visualize_trajectory(self, save_path: str = 'results/trajectory.png') -> None:
        """
        Visualize agent trajectories in an episode.

        Args:
            save_path: Path to save visualization
        """
        # TODO: Run episode while tracking positions
        _, success, info = self.run_episode()
        positions_A = info['positions_A']
        positions_B = info['positions_B']
        
        # TODO: Create grid visualization
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Draw grid
        grid = self.env.grid
        for i in range(self.env.grid_size[0]):
            for j in range(self.env.grid_size[1]):
                if grid[i, j] == 1:  # Obstacle
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor='black', edgecolor='gray'))
                elif grid[i, j] == 2:  # Target
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor='gold', edgecolor='gray'))
                else:  # Free
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor='white', edgecolor='gray'))
        
        # TODO: Plot agent paths
        if len(positions_A) > 1:
            path_A = np.array(positions_A)
            ax.plot(path_A[:, 1] + 0.5, path_A[:, 0] + 0.5, 'b-', linewidth=2, label='Agent A', alpha=0.7)
            ax.plot(path_A[0, 1] + 0.5, path_A[0, 0] + 0.5, 'bs', markersize=10, label='A Start')
            ax.plot(path_A[-1, 1] + 0.5, path_A[-1, 0] + 0.5, 'b*', markersize=15, label='A End')
        
        if len(positions_B) > 1:
            path_B = np.array(positions_B)
            ax.plot(path_B[:, 1] + 0.5, path_B[:, 0] + 0.5, 'r-', linewidth=2, label='Agent B', alpha=0.7)
            ax.plot(path_B[0, 1] + 0.5, path_B[0, 0] + 0.5, 'rs', markersize=10, label='B Start')
            ax.plot(path_B[-1, 1] + 0.5, path_B[-1, 0] + 0.5, 'r*', markersize=15, label='B End')
        
        # TODO: Mark key events (near target, coordination points)
        ax.set_xlim(0, self.env.grid_size[1])
        ax.set_ylim(0, self.env.grid_size[0])
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title(f'Agent Trajectories (Success: {success})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # TODO: Save figure
        save_dir = os.path.dirname(save_path)
        if save_dir:  # Only create directory if path is not just a filename
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def plot_communication_heatmap(self, save_path: str = 'results/comm_heatmap.png') -> None:
        """
        Create heatmap of communication signals across grid positions.

        Args:
            save_path: Path to save figure
        """
        # TODO: Sample communication signals at each grid position
        comm_map_A = np.zeros(self.env.grid_size)
        comm_map_B = np.zeros(self.env.grid_size)
        count_map = np.zeros(self.env.grid_size)
        
        # Run multiple episodes and collect communication at each position
        for _ in range(50):
            obs_A, obs_B = self.env.reset()
            with torch.no_grad():
                for _ in range(self.env.max_steps):
                    pos_A = self.env.agent_positions[0]
                    pos_B = self.env.agent_positions[1]
                    
                    masked_obs_A = apply_observation_mask(obs_A, self.mode)
                    masked_obs_B = apply_observation_mask(obs_B, self.mode)
                    
                    obs_A_t = torch.FloatTensor(masked_obs_A).unsqueeze(0).to(self.device)
                    obs_B_t = torch.FloatTensor(masked_obs_B).unsqueeze(0).to(self.device)
                    
                    _, comm_A = self.model_A(obs_A_t)
                    _, comm_B = self.model_B(obs_B_t)
                    
                    comm_map_A[pos_A[0], pos_A[1]] += comm_A.item()
                    comm_map_B[pos_B[0], pos_B[1]] += comm_B.item()
                    count_map[pos_A[0], pos_A[1]] += 1
                    count_map[pos_B[0], pos_B[1]] += 1
                    
                    action_A = self.model_A(obs_A_t)[0].argmax().item()
                    action_B = self.model_B(obs_B_t)[0].argmax().item()
                    
                    (obs_A, obs_B), _, done = self.env.step(
                        action_A, action_B, comm_A.item(), comm_B.item()
                    )
                    if done:
                        break
        
        # Normalize by count
        comm_map_A = np.divide(comm_map_A, count_map, out=np.zeros_like(comm_map_A), where=count_map!=0)
        comm_map_B = np.divide(comm_map_B, count_map, out=np.zeros_like(comm_map_B), where=count_map!=0)
        
        # TODO: Create heatmaps for both agents
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        im1 = ax1.imshow(comm_map_A, cmap='viridis', origin='upper')
        ax1.set_title('Agent A Communication Heatmap')
        ax1.set_xlabel('Column')
        ax1.set_ylabel('Row')
        plt.colorbar(im1, ax=ax1)
        
        im2 = ax2.imshow(comm_map_B, cmap='viridis', origin='upper')
        ax2.set_title('Agent B Communication Heatmap')
        ax2.set_xlabel('Column')
        ax2.set_ylabel('Row')
        plt.colorbar(im2, ax=ax2)
        
        # TODO: Show correlation with distance to target
        # (This is a simplified version - could be enhanced)
        
        # TODO: Save visualization
        save_dir = os.path.dirname(save_path)
        if save_dir:  # Only create directory if path is not just a filename
            os.makedirs(save_dir, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()

    def test_generalization(self, num_configs: int = 10) -> Dict:
        """
        Test generalization to new environment configurations.

        Args:
            num_configs: Number of test configurations

        Returns:
            Generalization performance statistics
        """
        # TODO: Generate new obstacle configurations
        original_grid = self.env.grid.copy()
        results = []
        
        for config_idx in range(num_configs):
            # Create new environment with different seed
            new_env = MultiAgentEnv(
                grid_size=self.env.grid_size,
                max_steps=self.env.max_steps,
                seed=1000 + config_idx
            )
            self.env = new_env
            
        # TODO: Test performance on each configuration
            stats = self.evaluate_performance(num_episodes=20)
            results.append(stats)
        
        # Restore original environment
        self.env.grid = original_grid
        
        # TODO: Compare to training performance
        avg_success_rate = np.mean([r['success_rate'] for r in results])
        avg_reward = np.mean([r['avg_reward'] for r in results])
        std_success_rate = np.std([r['success_rate'] for r in results])
        
        # TODO: Return generalization metrics
        return {
            'num_configs': num_configs,
            'avg_success_rate': avg_success_rate,
            'std_success_rate': std_success_rate,
            'avg_reward': avg_reward,
            'per_config_results': results
        }


def load_trained_models(checkpoint_dir: str, mode: str = 'full') -> Tuple[nn.Module, nn.Module]:
    """
    Load trained agent models from checkpoint.

    Args:
        checkpoint_dir: Directory containing saved models or path to checkpoint file
        mode: Observation masking mode

    Returns:
        model_A: Agent A's trained model
        model_B: Agent B's trained model
    """
    # TODO: Load model architectures
    input_dim = 11
    hidden_dim = 64
    num_actions = 5
    
    model_A = AgentDQN(input_dim=input_dim, hidden_dim=hidden_dim, num_actions=num_actions)
    model_B = AgentDQN(input_dim=input_dim, hidden_dim=hidden_dim, num_actions=num_actions)
    
    # TODO: Load trained weights
    # Check if checkpoint_dir is a file or directory
    if os.path.isfile(checkpoint_dir):
        # If it's a file, use it directly
        checkpoint_path = checkpoint_dir
    elif os.path.isdir(checkpoint_dir):
        # If it's a directory, look for checkpoint files
        checkpoint_path = os.path.join(checkpoint_dir, 'final.pth')
        if not os.path.exists(checkpoint_path):
            # Try to find latest checkpoint
            checkpoints = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_')]
            if checkpoints:
                latest = max(checkpoints, key=lambda x: int(x.split('_')[1].split('.')[0]))
                checkpoint_path = os.path.join(checkpoint_dir, latest)
            else:
                raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}")
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_dir}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_A.load_state_dict(checkpoint['network_A'])
    model_B.load_state_dict(checkpoint['network_B'])
    
    # TODO: Return initialized models
    return model_A, model_B


def create_evaluation_report(results: Dict, save_path: str = 'results/evaluation_report.json') -> None:
    """
    Create comprehensive evaluation report.

    Args:
        results: Evaluation results
        save_path: Path to save report
    """
    # TODO: Format results
    # Convert numpy types to native Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj
    
    formatted_results = convert_to_serializable(results)
    
    # TODO: Add summary statistics
    if 'performance' in formatted_results:
        perf = formatted_results['performance']
        formatted_results['summary'] = {
            'success_rate': perf.get('success_rate', 0.0),
            'avg_reward': perf.get('avg_reward', 0.0),
            'efficiency': perf.get('efficiency', 0.0)
        }
    
    # TODO: Save as JSON report
    # Ensure directory exists
    save_dir = os.path.dirname(save_path)
    if save_dir:  # Only create directory if path is not just a filename
        os.makedirs(save_dir, exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(formatted_results, f, indent=2)


def main():
    """
    Run full evaluation suite on trained models.
    """
    parser = argparse.ArgumentParser(description='Evaluate Multi-Agent DQN')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint directory or file')
    parser.add_argument('--mode', type=str, default=None,
                       choices=['independent', 'comm', 'full'],
                       help='Observation masking mode (auto-detected from path if not specified)')
    parser.add_argument('--num_episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--seed', type=int, default=641,
                       help='Random seed')
    parser.add_argument('--render', action='store_true',
                       help='Render episodes')
    
    args = parser.parse_args()
    
    # Auto-detect mode from checkpoint path if not specified
    if args.mode is None:
        checkpoint_path = args.checkpoint
        # Extract directory path if it's a file
        if os.path.isfile(checkpoint_path):
            checkpoint_dir = os.path.dirname(checkpoint_path)
        else:
            checkpoint_dir = checkpoint_path
        
        # Try to infer mode from path (e.g., results/full/models/ -> 'full')
        path_parts = checkpoint_dir.split(os.sep)
        if 'full' in path_parts:
            args.mode = 'full'
        elif 'comm' in path_parts:
            args.mode = 'comm'
        elif 'independent' in path_parts:
            args.mode = 'independent'
        else:
            args.mode = 'full'  # Default
    
    # TODO: Load trained models
    model_A, model_B = load_trained_models(args.checkpoint, args.mode)
    
    # TODO: Create environment
    env = MultiAgentEnv(seed=args.seed)
    
    # TODO: Initialize evaluator
    evaluator = MultiAgentEvaluator(env, model_A, model_B)
    
    # TODO: Run performance evaluation
    print("Evaluating performance...")
    performance_stats = evaluator.evaluate_performance(num_episodes=args.num_episodes)
    print(f"Success Rate: {performance_stats['success_rate']:.3f}")
    print(f"Average Reward: {performance_stats['avg_reward']:.2f}")
    
    # TODO: Analyze communication
    print("\nAnalyzing communication...")
    comm_analysis = evaluator.analyze_communication(num_episodes=20)
    print(f"Mean Communication A: {comm_analysis['mean_A']:.3f}")
    print(f"Mean Communication B: {comm_analysis['mean_B']:.3f}")
    print(f"Correlation: {comm_analysis['correlation']:.3f}")
    
    # TODO: Test generalization
    print("\nTesting generalization...")
    gen_results = evaluator.test_generalization(num_configs=10)
    print(f"Generalization Success Rate: {gen_results['avg_success_rate']:.3f}")
    
    # TODO: Create visualizations
    print("\nCreating visualizations...")
    # Determine output directory from checkpoint path
    checkpoint_path = os.path.abspath(args.checkpoint)
    if os.path.isfile(checkpoint_path):
        # If checkpoint is a file, go up two levels (models -> mode -> results)
        checkpoint_dir = os.path.dirname(checkpoint_path)
        mode_dir = os.path.dirname(checkpoint_dir)
        output_dir = os.path.join(mode_dir, 'evaluation')
    else:
        # If checkpoint is a directory, go up one level and add evaluation
        checkpoint_dir = checkpoint_path
        output_dir = os.path.join(checkpoint_dir, '..', 'evaluation')
        output_dir = os.path.normpath(output_dir)
        output_dir = os.path.abspath(output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    evaluator.visualize_trajectory(save_path=os.path.join(output_dir, 'trajectory.png'))
    evaluator.plot_communication_heatmap(save_path=os.path.join(output_dir, 'comm_heatmap.png'))
    
    # TODO: Generate report
    results = {
        'performance': performance_stats,
        'communication': comm_analysis,
        'generalization': gen_results
    }
    create_evaluation_report(results, save_path=os.path.join(output_dir, 'evaluation_report.json'))
    print(f"\nEvaluation complete! Results saved to {output_dir}")

if __name__ == '__main__':
    main()