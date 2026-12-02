# Upstream Attribution and Acknowledgments

This project builds on [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), which provides the Python-native *Slay the Spire 2* simulator and underlying game environment. The retained upstream base is `5d874e855ae1d0550d5c30416fadd7dbb0d133b7`.

## Upstream Permission

The original author has granted explicit written permission to use, modify, and publicly redistribute the Python simulator code as part of this project.

This project is developed primarily for academic research as part of Columbia University's ELEN E6885 Reinforcement Learning course. The permission is limited to personal, academic, and research purposes, excludes commercial use, and requires preservation of upstream attribution and original copyright notices.

This permission does not extend to third-party game assets.

## Research Extensions

This repository adds a hybrid agent combining Combat PPO, candidate-aware Card Selection PPO, and a rule-based strategic controller. Other contributions include card-selection observations and action interfaces, complete-episode reward accounting, controlled combat and card-policy experiments, and evaluation and reproducibility utilities.

Combat and Compact PPO use [SB3-contrib MaskablePPO](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib); the card-selection learner uses [PyTorch](https://pytorch.org/). The research applies established PPO methods rather than introducing a new PPO algorithm.

## Acknowledgments

Thanks to the author and contributors of [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) for the simulator and reinforcement learning environment, and to **Mega Crit** for creating *Slay the Spire 2*. We also acknowledge the PyTorch, Stable-Baselines3, and SB3-contrib communities.

Third-party code and game-related materials remain attributable to their respective creators.
