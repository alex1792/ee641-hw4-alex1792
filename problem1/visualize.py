"""
Visualization utilities for gridworld and policies.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
from typing import Optional, Tuple
import os


class GridWorldVisualizer:
    """
    Visualizer for gridworld environment, value functions, and policies.
    """

    def __init__(self, grid_size: int = 5):
        """
        Initialize visualizer.

        Args:
            grid_size: Size of grid
        """
        self.grid_size = grid_size

        # Define special positions
        self.start_pos = (0, 0)
        self.goal_pos = (4, 4)
        self.obstacles = [(1, 2), (2, 1)]
        self.penalties = [(3, 3), (3, 0)]

    def plot_value_function(self, values: np.ndarray, title: str = "Value Function", filename: str = "value_heatmap.png") -> None:
        """
        Plot value function as heatmap.

        Args:
            values: Value function V(s) for each state
            title: Plot title
        """
        # TODO: Reshape values to 2D grid
        value_grid = values.reshape(self.grid_size, self.grid_size)
        
        # TODO: Create heatmap with appropriate colormap
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(value_grid, cmap='viridis', aspect='auto')
        
        # TODO: Mark special cells (start, goal, obstacles, penalties)
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                pos = (i, j)
                value = value_grid[i, j]
                
                # Mark start
                if pos == self.start_pos:
                    ax.text(j, i, 'S', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='white')
                # Mark goal
                elif pos == self.goal_pos:
                    ax.text(j, i, 'G', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='white')
                # Mark obstacles
                elif pos in self.obstacles:
                    ax.text(j, i, 'X', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='red')
                # Mark penalties
                elif pos in self.penalties:
                    ax.text(j, i, 'P', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='white')
                else:
                    ax.text(j, i, f'{value:.2f}', ha='center', va='center', 
                           fontsize=10, color='white')
        
        # TODO: Add colorbar and labels
        plt.colorbar(im, ax=ax, label='Value')
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        
        # TODO: Save figure to results/visualizations/
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/{filename}', dpi=150, bbox_inches='tight')
        plt.close()

        # raise NotImplementedError

    def plot_policy(self, policy: np.ndarray, title: str = "Optimal Policy", filename: str = "policy_arrows.png") -> None:
        """
        Plot policy with arrows showing optimal actions.

        Args:
            policy: Array of optimal actions for each state
            title: Plot title
        """
        # TODO: Create grid plot
        # TODO: For each state:
        #       - Draw arrow indicating action direction
        #       - Handle special cells appropriately
        # TODO: Mark start, goal, obstacles, penalties
        # TODO: Save figure to results/visualizations/

         # Action directions: UP, RIGHT, DOWN, LEFT
        action_dirs = {
            0: (0, -1),  # UP
            1: (1, 0),   # RIGHT
            2: (0, 1),   # DOWN
            3: (-1, 0)   # LEFT
        }
        
        action_symbols = {
            0: '↑',
            1: '→',
            2: '↓',
            3: '←'
        }
        
        # Reshape policy to 2D grid
        policy_grid = policy.reshape(self.grid_size, self.grid_size)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Draw grid
        for i in range(self.grid_size + 1):
            ax.axhline(i - 0.5, color='gray', linewidth=0.5)
            ax.axvline(i - 0.5, color='gray', linewidth=0.5)
        
        # Plot arrows for each state
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                pos = (i, j)
                state = i * self.grid_size + j
                action = policy_grid[i, j]
                
                # Skip obstacles
                if pos in self.obstacles:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                               facecolor='black', edgecolor='gray'))
                    ax.text(j, i, 'X', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='white')
                    continue
                
                # Mark special cells with background
                if pos == self.goal_pos:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                               facecolor='green', alpha=0.5, edgecolor='gray'))
                    ax.text(j, i, 'G', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='black')
                elif pos in self.penalties:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                               facecolor='red', alpha=0.5, edgecolor='gray'))
                    ax.text(j, i, 'P', ha='center', va='center', 
                           fontsize=14, fontweight='bold', color='black')
                elif pos == self.start_pos:
                    ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                               facecolor='yellow', alpha=0.5, edgecolor='gray'))
                
                # Draw arrow
                dx, dy = action_dirs[action]
                ax.arrow(j, i, dx * 0.3, dy * 0.3, head_width=0.15, 
                        head_length=0.1, fc='blue', ec='blue', linewidth=2)
        
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        
        # Save figure
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/{filename}', dpi=150, bbox_inches='tight')
        plt.close()

        # raise NotImplementedError

    def plot_q_function(self, q_values: np.ndarray, title: str = "Q-Function", filename: str = "q_functions.png") -> None:
        """
        Plot Q-function with multiple subplots for each action.

        Args:
            q_values: Q-function Q(s,a)
            title: Plot title
        """
        # TODO: Create subplot for each action
        # TODO: For each action:
        #       - Show Q-values as heatmap
        #       - Mark special cells
        # TODO: Add overall title and save

        action_names = ['UP', 'RIGHT', 'DOWN', 'LEFT']
        n_actions = len(action_names)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()
        
        for action in range(n_actions):
            ax = axes[action]
            q_grid = q_values[:, action].reshape(self.grid_size, self.grid_size)
            
            im = ax.imshow(q_grid, cmap='viridis', aspect='auto')
            
            # Mark special cells
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    pos = (i, j)
                    q_val = q_grid[i, j]
                    
                    if pos == self.start_pos:
                        ax.text(j, i, 'S', ha='center', va='center', 
                               fontsize=10, fontweight='bold', color='white')
                    elif pos == self.goal_pos:
                        ax.text(j, i, 'G', ha='center', va='center', 
                               fontsize=10, fontweight='bold', color='white')
                    elif pos in self.obstacles:
                        ax.text(j, i, 'X', ha='center', va='center', 
                               fontsize=10, fontweight='bold', color='red')
                    elif pos in self.penalties:
                        ax.text(j, i, 'P', ha='center', va='center', 
                               fontsize=10, fontweight='bold', color='white')
                    else:
                        ax.text(j, i, f'{q_val:.2f}', ha='center', va='center', 
                               fontsize=8, color='white')
            
            plt.colorbar(im, ax=ax)
            ax.set_title(f'{action_names[action]}', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/{filename}', dpi=150, bbox_inches='tight')
        plt.close()

        return 

        # raise NotImplementedError

    def plot_convergence(self, vi_history: list, qi_history: list, filename: str = "convergence.png") -> None:
        """
        Plot convergence curves for both algorithms.

        Args:
            vi_history: Value iteration convergence history
            qi_history: Q-iteration convergence history
        """
        # TODO: Plot Bellman error vs iteration for both algorithms
        # TODO: Use log scale for y-axis
        # TODO: Add legend and labels
        # TODO: Save figure
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        vi_iterations = range(1, len(vi_history) + 1)
        qi_iterations = range(1, len(qi_history) + 1)
        
        ax.semilogy(vi_iterations, vi_history, 'b-o', label='Value Iteration', linewidth=2, markersize=4)
        ax.semilogy(qi_iterations, qi_history, 'r-s', label='Q-Iteration', linewidth=2, markersize=4)
        
        ax.set_xlabel('Iteration', fontsize=12)
        ax.set_ylabel('Bellman Error (log scale)', fontsize=12)
        ax.set_title('Algorithm Convergence Comparison', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        # Save figure
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/{filename}', dpi=150, bbox_inches='tight')
        plt.close()

        return
        # raise NotImplementedError

    def create_comparison_figure(self, vi_values: np.ndarray, qi_values: np.ndarray,
                                vi_policy: np.ndarray, qi_policy: np.ndarray, filename: str = "comparison.png") -> None:
        """
        Create comparison figure showing both algorithms' results.

        Args:
            vi_values: Value function from Value Iteration
            qi_values: Value function from Q-Iteration
            vi_policy: Policy from Value Iteration
            qi_policy: Policy from Q-Iteration
        """
        # TODO: Create 2x2 subplot
        #       - Top left: VI value function
        #       - Top right: QI value function
        #       - Bottom left: VI policy
        #       - Bottom right: QI policy
        # TODO: Highlight any differences
        # TODO: Save comprehensive comparison figure

        fig, axes = plt.subplots(2, 2, figsize=(14, 14))
        
        # Top left: VI value function
        ax = axes[0, 0]
        vi_grid = vi_values.reshape(self.grid_size, self.grid_size)
        im = ax.imshow(vi_grid, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax)
        ax.set_title('Value Iteration: Value Function', fontsize=12, fontweight='bold')
        
        # Top right: QI value function
        ax = axes[0, 1]
        qi_grid = qi_values.reshape(self.grid_size, self.grid_size)
        im = ax.imshow(qi_grid, cmap='viridis', aspect='auto')
        plt.colorbar(im, ax=ax)
        ax.set_title('Q-Iteration: Value Function', fontsize=12, fontweight='bold')
        
        # Bottom left: VI policy
        ax = axes[1, 0]
        self._plot_policy_on_axes(ax, vi_policy, 'Value Iteration: Policy')
        
        # Bottom right: QI policy
        ax = axes[1, 1]
        self._plot_policy_on_axes(ax, qi_policy, 'Q-Iteration: Policy')
        
        plt.tight_layout()
        
        # Save figure
        os.makedirs('results/visualizations', exist_ok=True)
        plt.savefig(f'results/visualizations/{filename}', dpi=150, bbox_inches='tight')
        plt.close()

        return

        # raise NotImplementedError

    def _plot_policy_on_axes(self, ax, policy: np.ndarray, title: str):
            """Helper method to plot policy on given axes."""
            action_dirs = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
            policy_grid = policy.reshape(self.grid_size, self.grid_size)
            
            for i in range(self.grid_size + 1):
                ax.axhline(i - 0.5, color='gray', linewidth=0.5)
                ax.axvline(i - 0.5, color='gray', linewidth=0.5)
            
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    pos = (i, j)
                    action = policy_grid[i, j]
                    
                    if pos in self.obstacles:
                        ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                                facecolor='black', edgecolor='gray'))
                        ax.text(j, i, 'X', ha='center', va='center', 
                            fontsize=10, fontweight='bold', color='white')
                        continue
                    
                    if pos == self.goal_pos:
                        ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                                facecolor='green', alpha=0.5, edgecolor='gray'))
                    elif pos in self.penalties:
                        ax.add_patch(plt.Rectangle((j-0.5, i-0.5), 1, 1, 
                                                facecolor='red', alpha=0.5, edgecolor='gray'))
                    
                    dx, dy = action_dirs[action]
                    ax.arrow(j, i, dx * 0.3, dy * 0.3, head_width=0.15, 
                            head_length=0.1, fc='blue', ec='blue', linewidth=1.5)
            
            ax.set_xlim(-0.5, self.grid_size - 0.5)
            ax.set_ylim(-0.5, self.grid_size - 0.5)
            ax.set_aspect('equal')
            ax.invert_yaxis()
            ax.set_title(title, fontsize=12, fontweight='bold')


def visualize_results():
    """
    Load and visualize saved results from training.
    """
    # TODO: Load saved value functions and policies
    # TODO: Create visualizer instance
    # TODO: Generate all visualization plots
    # TODO: Print summary statistics
    # Load saved results
    vi_data = np.load('results/value_function.npz')
    qi_data = np.load('results/q_function.npz')
    
    vi_values = vi_data['values']
    vi_policy = vi_data['policy']
    qi_values = qi_data['values']
    qi_policy = qi_data['policy']
    qi_q_values = qi_data['q_values']
    
    # Create visualizer
    visualizer = GridWorldVisualizer()
    
    # Generate visualizations
    print("Generating visualizations...")
    visualizer.plot_value_function(vi_values, "Value Iteration: Value Function", "vi_value_heatmap.png")
    visualizer.plot_value_function(qi_values, "Q-Iteration: Value Function", "qi_value_heatmap.png")
    visualizer.plot_policy(vi_policy, "Value Iteration: Optimal Policy", "vi_policy_arrows.png")
    visualizer.plot_policy(qi_policy, "Q-Iteration: Optimal Policy", "qi_policy_arrows.png")
    visualizer.plot_q_function(qi_q_values, "Q-Function (All Actions)", "q_functions.png")
    visualizer.create_comparison_figure(vi_values, qi_values, vi_policy, qi_policy, "comparison.png")
    
    print("Visualizations saved to results/visualizations/")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("Summary Statistics")
    print("="*50)
    print(f"Value Iteration iterations: {vi_data['iterations']}")
    print(f"Q-Iteration iterations: {qi_data['iterations']}")
    print(f"Max value (VI): {np.max(vi_values):.4f}")
    print(f"Max value (QI): {np.max(qi_values):.4f}")
    print(f"Policy match: {np.array_equal(vi_policy, qi_policy)}")

    return

    # raise NotImplementedError


if __name__ == '__main__':
    visualize_results()