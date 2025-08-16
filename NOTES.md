Implementation notes & next steps:
- The EVCalculator.estimate_action_evs currently uses a simplified response model for opponents. For higher fidelity
  you can implement opponent policy sampling (e.g. sample opponent actions using agents/players.py) and simulate full
  bet-tree (call, raise, re-raise). This is computationally heavier but produces better labels.

- Dataset augmentation: collect also postflop states (flop/turn/river) by exposing more 'phase' snapshots in DatasetGenerator.

- RL extension: once you have a stable supervised model, you can bootstrap an RL policy (PPO) with the model as starting policy.

- Integration: model_wrapper.decide returns an action index aligned with DEFAULT_ACTIONS. Map index to concrete action in
  your bot and apply with human confirmation.