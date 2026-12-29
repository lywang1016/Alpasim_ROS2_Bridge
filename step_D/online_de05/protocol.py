"""DE05 home validation. D denotes causal input, E denotes recorded input."""
MODE = dict(B="D", C="E", D="D", E="E")
ORDER = tuple(f"{group}-{scene}" for scene in ("S5", "S4", "S2") for group in "BCDE")
