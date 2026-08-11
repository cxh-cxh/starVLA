"""UniT latent-action tokenizer backend for StarVLA's LaWAM policy.

Vendored from XPENG's UniT (GR00T N1.5-based VQ-VAE, vision-anchored
cross-reconstruction). Exposes ``load_unit_lam`` producing a frozen
:class:`UnitLAMBackend` that drives UniT's vision-only path (pv=1, pa=0) so the
LaWAM policy can use UniT as a swappable latent-action tokenizer.
"""

from .lam_backend import UnitLAMBackend, load_unit_lam

__all__ = ["UnitLAMBackend", "load_unit_lam"]
