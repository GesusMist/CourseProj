# Native arithmetic clarification before GPU execution

The protocol's algebraic expression `g_clean / (1 + sigma**2)` denotes the direct
Euler coefficient applied to the clean gradient. The actual frozen sampler computes
`a = 1 / (1 + sigma**2)`, then `(a * clean_gradient).to(sample.dtype).float()`.
The native multiplication and BF16 cast, not an independently implemented division,
are authoritative for this experiment. The runner calls the existing
`staged_latent_gradient` stop mode and requires bytewise equality with the pinned
saved direct gradient before any new response probe.

This clarification changes no mode, input, requested step, trust bound, selection,
probe order or stopping rule. No GPU measurement has been run for this experiment
at the time this clarification was written. The original protocol JSON and its
configuration hash remain unchanged.
