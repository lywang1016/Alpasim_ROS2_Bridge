"""Count the unique parameters of the verified Edge snapshot off the driving path."""

import hashlib
import json
import sys
from alpamayo2_edge.checkpoint import load_model


def audit(path):
    model, details = load_model(str(path), device="cpu", local_files_only=True)
    names = {
        name: list(p.shape) for name, p in model.named_parameters(remove_duplicate=True)
    }
    count = sum(p.numel() for p in model.parameters())
    return dict(
        unique_parameters=count,
        parameter_tensors=len(names),
        shape_sha256=hashlib.sha256(
            json.dumps(names, sort_keys=True).encode()
        ).hexdigest(),
        dtype=str(next(model.parameters()).dtype),
        unexpected=len(details["unexpected_keys"]),
        missing=len(details["missing_keys"]),
    )


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1])))
