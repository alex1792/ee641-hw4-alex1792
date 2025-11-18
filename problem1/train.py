"""
Training script for Value Iteration and Q-Iteration.
"""

import numpy as np
import argparse
import json
import os
from environment import GridWorldEnv
from value_iteration import ValueIteration
from q_iteration import QIteration


def main():
    """
    Run both algorithms and save results.
    """
    parser = argparse.ArgumentParser(description='Train RL algorithms on GridWorld')
    parser.add_argument('--seed', type=int, default=641, help='Random seed')
    parser.add_argument('--gamma', type=float, default=0.95, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1e-4, help='Convergence threshold')
    parser.add_argument('--max_iter', type=int, default=1000, help='Maximum iterations')
    args = parser.parse_args()

    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('results/visualizations', exist_ok=True)

    # TODO: Initialize environment with seed
    env = GridWorldEnv(seed=args.seed)
    
    # TODO: Run Value Iteration
    #       - Create ValueIteration solver
    #       - Solve for optimal values
    #       - Extract policy
    #       - Save results
    print("Running Value Iteration...")
    vi = ValueIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    vi_values, vi_iterations = vi.solve(max_iterations=args.max_iter)
    vi_policy = vi.extract_policy(vi_values)

    print(f"Value Iteration converged in {vi_iterations} iterations")

    np.savez('results/value_function.npz', values=vi_values, policy=vi_policy, iterations=vi_iterations)

    # TODO: Run Q-Iteration
    #       - Create QIteration solver
    #       - Solve for optimal Q-values
    #       - Extract policy and values
    #       - Save results

    print("Running Q-Iteration...")
    qi = QIteration(env, gamma=args.gamma, epsilon=args.epsilon)
    qi_q_values, qi_iterations = qi.solve(max_iterations=args.max_iter)
    qi_policy = qi.extract_policy(qi_q_values)
    qi_values = qi.extract_values(qi_q_values)
    
    print(f"Q-Iteration converged in {qi_iterations} iterations")

    np.savez('results/q_function.npz', q_values=qi_q_values, values=qi_values, policy=qi_policy, iterations=qi_iterations)
    
    # TODO: Compare algorithms
    #       - Print convergence statistics
    #       - Check if policies match
    #       - Save comparison results
    print("\n" + "="*50)
    print("Algorithm Comparison")
    print("="*50)
    print(f"Value Iteration iterations: {vi_iterations}")
    print(f"Q-Iteration iterations: {qi_iterations}")

    # Check if policies match
    policy_match = np.array_equal(vi_policy, qi_policy)
    print(f"Policies match: {policy_match}")
    
    if not policy_match:
        diff_states = np.where(vi_policy != qi_policy)[0]
        print(f"Policy differences in {len(diff_states)} states: {diff_states}")
    
    # Value function comparison
    value_diff = np.max(np.abs(vi_values - qi_values))
    print(f"Maximum value difference: {value_diff:.6f}")
    
    # Save comparison results
    comparison = {
        'vi_iterations': int(vi_iterations),
        'qi_iterations': int(qi_iterations),
        'policy_match': bool(policy_match),
        'max_value_diff': float(value_diff),
        'gamma': args.gamma,
        'epsilon': args.epsilon
    }
    
    with open('results/comparison.json', 'w') as f:
        json.dump(comparison, f, indent=2)
    
    print("\nResults saved to results/ directory")

    return

    raise NotImplementedError


if __name__ == '__main__':
    main()