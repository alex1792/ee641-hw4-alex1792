# plot_training_curves.py
import json
import matplotlib.pyplot as plt
import numpy as np
import os

modes = ['independent', 'comm', 'full']
colors = {'independent': 'red', 'comm': 'blue', 'full': 'green'}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

for mode in modes:
    log_path = f'results/{mode}/training_log.json'
    if os.path.exists(log_path):
        with open(log_path, 'r') as f:
            data = json.load(f)
        
        episodes = data['episodes']
        rewards = data['rewards']
        successes = data['successes']
        
        # Plot average reward
        ax1.plot(episodes, rewards, label=f'{mode}', color=colors[mode], alpha=0.7)
        
        # Plot success rate (moving average)
        window = 500
        success_ma = []
        for i in range(len(successes)):
            start = max(0, i - window + 1)
            success_ma.append(np.mean(successes[start:i+1]))
        ax2.plot(episodes, success_ma, label=f'{mode}', color=colors[mode], alpha=0.7)

ax1.set_xlabel('Episode')
ax1.set_ylabel('Average Reward')
ax1.set_title('Training Curves: Average Reward')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.set_xlabel('Episode')
ax2.set_ylabel('Success Rate (Moving Average)')
ax2.set_title('Training Curves: Success Rate')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/training_curves.png', dpi=150, bbox_inches='tight')
print("Training curves saved to results/training_curves.png")