"""Swappable LAM backends for the LaWAM policy.

Each backend exposes the interface the policy reads from the LAM via
`latent_action_model.core.lam_model.load_latent_action_model(ckpt, yaml, backend=...)`:

  - `lawam`   (default): LaWAM's native DINOv3 feature-space VAE
                (`latent_action_model.core.lam_model.load_latent_action_model`).
  - `dreamdojo`: DreamDojo's pixel-space VAE, adapted to the same interface
                (see `dreamdojo.lam_backend`).

Both condition the same StarVLA flow-matching action head and are directly
comparable in the LAM-swap alignment experiment.
"""