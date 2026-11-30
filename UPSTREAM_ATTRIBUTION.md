# Upstream Attribution

This project builds upon [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent), which provides the underlying Python-native *Slay the Spire 2* simulator, game mechanics, and reinforcement learning environment.

The [upstream README](https://github.com/zhiyue/sts2-rl-agent/blob/main/README.md) explicitly states that it is intended for research and educational purposes. I have also personally contacted the original author by email regarding the use and extension of their work for this academic research project.

The retained upstream base is 5d874e855ae1d0550d5c30416fadd7dbb0d133b7, established by retained provenance; it is not a claim about the current upstream head.

## Project Extensions

This repository extends the upstream implementation with:

- A modular hybrid agent combining Combat PPO, candidate-aware Card Selection PPO, and rule-based strategic decisions.
- A task-specific card-selection observation and action representation, including shared candidate scoring and a separate Skip action.
- Complete-episode PPO training and terminal reward accounting for card selection.
- Controlled experiments involving combat training, initial HP conditions, build-aware observations, and training-origin diversity.
- Statistical evaluation, training diagnostics, and reproducibility materials.

Combat PPO builds on SB3-contrib MaskablePPO, while the card-selection learner is implemented using PyTorch.

## Acknowledgments

I would like to thank the contributors of [zhiyue/sts2-rl-agent](https://github.com/zhiyue/sts2-rl-agent) for developing and sharing the underlying simulator and reinforcement learning infrastructure, which provided an important foundation for this project.

I would also like to acknowledge **Mega Crit**, the developer of *Slay the Spire 2*, for creating the game and supporting community creativity through [modding](https://megacrit.com/faq/) and [Steam Workshop integration](https://steamcommunity.com/workshop/about/?appid=2868840&l=english). The game's strategic depth and deck-building mechanics provide a compelling environment for exploring reinforcement learning and long-horizon decision-making.

Finally, I acknowledge the developers and contributors of PyTorch, Stable-Baselines3, and SB3-contrib for providing the reinforcement learning tools used in this research.
