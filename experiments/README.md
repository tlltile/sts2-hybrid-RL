# Experiments

Use the [research-question index](../docs/experiments.md) for implementation, configuration, evidence, statistics commands and report sections.

[origin_diversity/](origin_diversity/) provides a lazy semantic namespace over the canonical diversity, admission and recovery modules. For example, source users can access the pure metadata contract through:

    from experiments.origin_diversity import contracts

The public attributes are contracts, training, evaluation, development_reuse, development_wave, event_admission, combat_admission, recovery_state, recovery and replacement_wave. Each returns its original backend module object. This is an import interface, not a training/evaluation command; dotted imports such as experiments.origin_diversity.contracts are not provided.

Canonical source-bound implementations remain under [phase8/](../phase8/). Moving them would change paths/hashes authenticated by historical recovery and constructor-admission protocols. The semantic interface neither changes those checks nor makes missing artifacts available.
