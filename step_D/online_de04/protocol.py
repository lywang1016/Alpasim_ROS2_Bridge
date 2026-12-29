"""DE04 protocol. Preserve the causal/recorded split independently of refinement."""
MODE = dict(B="D", C="E", D="D", E="E")
ORDER = ("D-S2", "D-S5", "E-S5", "D-S4", "E-S4", "D-S1c", "E-S1c",
         "D-S3", "E-S3", "E-S2") + tuple(
    f"{g}-{r}" for g in "BC" for r in ("S2", "S4", "S5", "S1c", "S3")
)

