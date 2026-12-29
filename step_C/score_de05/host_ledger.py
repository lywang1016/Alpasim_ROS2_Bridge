"""DE05 host-only cost ledger. Keep RPC transport and native solver diagnostics distinct."""

from pathlib import Path


def install(root: Path):
    file = root / "step_C/online_c02/datasets.py"
    text = file.read_text()
    old = """        and all(
            not z["timeout"] and not z["error"] and not z["fallback"]
            for z in [*driver.values(), *rpc.values()]
        ),"""
    new = """        and all(not (z["timeout"] or z["error"]) for z in [*driver.values(), *rpc.values()])
        and all(not z["fallback"] for z in driver.values())
        and {k for k, z in rpc.items() if z["fallback"]}
        == {int(c["t0_us"]) for c in controls[:-1] if c["failed"]},"""
    if text.count(old) != 1:
        raise ValueError("unexpected DE04 cost audit")
    file.write_text(text.replace(old, new))
