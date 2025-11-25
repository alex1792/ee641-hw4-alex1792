# EE641 Homework 04 Report
- **name**: Yu-Hung Kung
- **uscid**: 3431428440
- **email**: yuhungku@usc.edu

## Problem 1

### 1. Convergence Iterations

Both algorithms converged within similar iteration counts:

- **Value Iteration**: 59 iterations
- **Q-Iteration**: 60 iterations

The convergence threshold was set to ε = 0.0001, and both algorithms successfully reached this threshold. The slight difference in iteration count (1 iteration) is within expected variance and demonstrates that both algorithms have similar convergence properties for this problem.

### 2. Final Value Function Visualization

The final value functions for both algorithms are visualized as heatmaps in:
- ![img](problem1/results/visualizations/vi_value_heatmap.png)
- ![img](problem1/results/visualizations/qi_value_heatmap.png)

Both heatmaps show:
- **Highest values** near the goal state (4,4), with values approaching the goal reward of +10
- **Lowest values** at penalty states (3,3) and (3,0), showing negative values due to the -5 penalty
- **Gradient pattern** from start (0,0) to goal (4,4), indicating the expected value of reaching the goal from each state
- **Obstacle states** (1,2) and (2,1) have values that reflect the cost of navigating around them

The value functions are nearly identical between the two algorithms, with a maximum difference of only 8.47×10⁻⁵, confirming that both methods converge to the same optimal value function.

### 3. Optimal Policy Visualization

The optimal policies are visualized with arrows in:
- ![img](problem1/results/visualizations/vi_policy_arrows.png)
- ![img](problem1/results/visualizations/qi_policy_arrows.png)

Key observations from the policy visualizations:
- **Path to goal**: The policy shows a clear path from start (0,0) to goal (4,4), avoiding obstacles
- **Obstacle avoidance**: The policy navigates around obstacles at (1,2) and (2,1)
- **Penalty avoidance**: The policy avoids penalty states when possible
- **Action selection**: Most states point toward the goal, with some states showing alternative paths due to stochastic transitions

Interestingly, the policies from Value Iteration and Q-Iteration are **not identical** (`policy_match: false`), despite having nearly identical value functions. This occurs because multiple actions may have very similar Q-values in certain states, and the `argmax` operation can select different actions when values are within numerical precision. However, the maximum value difference of 8.47×10⁻⁵ indicates that these policy differences have negligible impact on expected returns.

### 4. Convergence Rate Comparison

Both algorithms demonstrate similar convergence characteristics:

- **Convergence speed**: Value Iteration (59 iterations) and Q-Iteration (60 iterations) converged in nearly the same number of iterations
- **Convergence pattern**: Both algorithms follow similar exponential decay patterns in Bellman error
- **Computational complexity**: 
  - Value Iteration: O(|S|²|A|) per iteration (computes Q-values for all states, then takes max)
  - Q-Iteration: O(|S|²|A|) per iteration (updates Q-values for all state-action pairs)

The convergence comparison is visualized in `results/visualizations/comparison.png`, which shows both algorithms' value functions and policies side-by-side.

**Key Insight**: The similar convergence rates indicate that both algorithms are equally effective for this problem size. The choice between them often depends on whether you need the value function (Value Iteration) or the action-value function (Q-Iteration) for downstream tasks.

### 5. Impact of Stochastic Transitions on Optimal Policy

The stochastic transition dynamics (P(intended) = 0.8, P(drift left) = 0.1, P(drift right) = 0.1) significantly affect the optimal policy in several ways:

#### 5.1 Risk-Averse Navigation

The policy shows **conservative navigation** around obstacles and penalties:
- When near obstacles, the policy may choose actions that keep the agent further away to account for the 20% probability of unintended movement
- The agent avoids taking risky shortcuts that could result in hitting obstacles or penalties due to drift

#### 5.2 Wider Safety Margins

The optimal policy maintains **larger safety margins** around obstacles:
- Instead of moving directly adjacent to obstacles, the policy often chooses paths that provide buffer space
- This accounts for the stochastic drift that could push the agent into an obstacle or penalty

#### 5.3 Multiple Near-Optimal Paths

Due to stochasticity, **multiple paths may have similar expected values**:
- The policy may show different actions in states where multiple paths are equally good
- This is why Value Iteration and Q-Iteration produced slightly different policies (though with identical expected values)

#### 5.4 Goal-Directed Behavior with Uncertainty

The policy demonstrates **goal-directed behavior** while accounting for uncertainty:
- Actions generally point toward the goal, but account for the probability of drift
- The agent may choose slightly longer paths that are more robust to stochastic transitions
- Near the goal, the policy becomes more aggressive since the high reward (+10) outweighs the risk of drift

#### 5.5 Comparison with Deterministic Case

In a deterministic environment (P(intended) = 1.0), the optimal policy would:
- Take the shortest path to the goal
- Move directly adjacent to obstacles (no need for safety margins)
- Have a unique optimal policy in most states

The stochastic case requires the policy to:
- Account for expected drift in transition probabilities
- Balance between shortest path and safety
- Consider the expected value over all possible next states

**Conclusion**: The stochastic transitions make the optimal policy more conservative and robust, prioritizing expected value over shortest path length. This is evident in the policy visualizations, where the agent takes slightly longer but safer routes to the goal.

## Problem 2

### Training Setup

| Hyperparameter        | Value |
|-----------------------|-------|
| Episodes              | 5000  |
| Learning rate         | 3e-4  |
| Batch size            | 64    |
| Discount factor (γ)   | 0.99  |
| Replay buffer size    | 10 000 |
| Hidden dimension      | 64    |
| Target update freq.   | 500 episodes |
| Epsilon schedule      | ε_start = 1.0, ε_end = 0.2, ε_decay = 0.9998 |
| Seed                  | 641   |

### Training Curves
![img](/problem2/results/training_curves.png)

- Training curves are saved in `problem2/results/training_curves.png`.
- Average reward steadily increases for all three configurations, but success-rate curves remain highly volatile. In the independent setting the agents frequently learn the suboptimal “single arrival” strategy: reaching the target one at a time yields +2 reward and explains why reward rises even when success rate stays low.

### Final Evaluation (100 episodes)

| Mode         | Success Rate | Avg Reward | Avg Episode Length | Efficiency (success/length) |
|--------------|--------------|-----------|--------------------|-----------------------------|
| Independent  | 0.05         | 21.33     | 47.74              | 0.0010                      |
| Comm         | **0.07**     | 18.42     | 46.96              | **0.0015**                  |
| Full         | 0.06         | **27.60** | 47.39              | 0.0012                      |

- Generalization tests (10 unseen layouts per mode) remained very low: average success rates were 4.5% (independent), 6% (comm), and 3.5% (full), so none of the policies transferred reliably beyond the training distribution.

### Comparison & Analysis

1. **Information vs. Coordination**
   - **Independent:** Without communication or distance cues, agents rely purely on local 3×3 observations and ε-greedy exploration. Evaluation success reached only 5%, reinforcing how hard it is to synchronize purely through independent learning.
   - **Comm:** Sharing a single learned scalar improved coordination slightly (7% success and the highest efficiency), indicating the agents discovered a basic signaling convention even though overall performance is still low.
   - **Full:** Adding distance information raised average reward to 27.6 (agents score more +2 single arrivals) but did not raise success rate beyond 6%, suggesting the extra feature is not yet translated into better coordination.

2. **Learned Strategies**
   - **Independent:** Behaviors favor rushing the goal individually; the +2 reward for single arrivals dominates, and simultaneous success remains rare.
   - **Comm:** Communication heatmaps show stable mean signals (≈0.37 vs. 0.59) with modest variance, implying the agents use the scalar to gate when to wait versus move.
   - **Full:** Distance cues seem to encourage agents to approach each other but not to delay entry, so most gains still come from single arrivals instead of coordinated ones.

3. **Training Volatility**
   - “Recent success rate” oscillates even late in training because each episode samples a new random grid and the multi-agent setting is inherently non-stationary. Fluctuations of ±10 ppt are expected under this exploration-heavy regime.

### Key Takeaways

- Learned communication alone offers the largest boost to coordination and efficiency.
- Independent agents can reach the goal quickly but rarely synchronize; reward increases mainly through single arrivals.
- Adding distance information did not help under the current architecture, suggesting the need for better feature encoding or curriculum learning.
- None of the trained policies generalized to unseen layouts, highlighting a major limitation of the present training configuration.