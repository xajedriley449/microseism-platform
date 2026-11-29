# chazhi_6306_new2

This is an independent restart, not an extension of chazhi_6306_new.

- Never modify the old project. Migration copies selected source data only.
- Current milestone: coordinate alignment, domain audit, voxel definition and traceable geology preparation. Do not add neural models, training or ablation packages without a new user request.
- Keep raw files immutable. Record hashes and source rows. Do not silently impute times, clip outliers into boundary cells, infer a vertical datum, or discard events outside the face.
- Face boundary, study domain, background extent and geological coverage are distinct objects.
- A proposed domain may use only declared pre-cutoff events; all-catalog extents are descriptive diagnostics. Final domain needs documented survey/geological basis.
- Unknown geology stays unknown. Do not prohibit high-energy events in soft rock or permanently mask previous event sites without supported evidence.
- Keep event coordinates in 3D; projection overlap does not imply identical rock volume.
- Run meaningful unittest checks for changed geometry/data logic. Never present synthetic demonstrations as real 6306 results.
- New deliverables and docs use Chinese explanations and explicit pending-data status.
