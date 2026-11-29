"""Run the same 6306 decoder with a longer, validation-selected epoch schedule."""

from pathlib import Path
import json

import train_residual as experiment


def main():
    source = Path(__file__).resolve().parent
    initial_lock = source / "validation_lock.json"
    selected = json.loads(initial_lock.read_text(encoding="utf-8"))
    if selected["epoch"] != 5 or selected["strength"] == 0:
        raise ValueError("Extension requires a rising nonzero correction at the original validation cap")
    target = source / "extended"
    target.mkdir(exist_ok=True)
    experiment.write_json(target / "extension_protocol.json", {
        "rationale": "epoch 5, the original cap, was chosen on validation; repeat to epochs 12 and 20",
        "original_validation_lock_sha256": experiment.sha(initial_lock),
        "launcher_sha256": experiment.sha(Path(__file__)),
        "choice": "select from 0, 2, 5, 12, and 20 on the unchanged 33 validation events",
        "conditions": "same split, frozen encoders, seeds, causal priors, objective, optimizer, and scale set",
    })
    experiment.OUT = target
    experiment.EPOCHS = (2, 5, 12, 20)
    experiment.main()


if __name__ == "__main__":
    main()
