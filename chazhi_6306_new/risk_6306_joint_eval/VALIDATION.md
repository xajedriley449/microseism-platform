# Validation

- Date: 2026-11-02.
- 25/25 tests passed using `python -m risk_6306_joint_eval.run check`.
- Test runtime: Python 3.11, PyTorch 2.15.0+cpu in the assistant workspace. This is NOT the original env2 and NOT a validation of real CUDA predictions.
- Exact SHA-256 equivalence verified for all 24 frozen compatibility files against the current VS Code source and the executed direct4d protocol implementation entries.
- Full synthetic flow: six period/seed tasks, two checkpoint arms, seven distributions, 84 summary rows, original-event mapping, paired block intervals, coverage/paired charts, six-projection and XYZ event-case images, ZIP export.
- Synthetic checkpoints use the actual frozen network architecture with deterministic initialized weights; no optimizer or real-data training was run.
- PNG inspection completed for synthetic six-view and XYZ case layouts. Synthetic values are not scientific results.
- Reference-output alteration and cached-field hash corruption are rejected in tests.
- No real 6306 data, model weights or generated real metrics are bundled.
- Real source hash checks, original-env identity checks and all 12 frozen model replays execute on the user's machine before evaluation results are accepted.
- Local VS Code connection was read-only for source editing (handoff mode); package delivered separately rather than claiming installation.
