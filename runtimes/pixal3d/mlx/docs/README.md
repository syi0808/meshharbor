# Notes from the port's development

These documents were written for `syi0808/pixal3d-mlx` before its code moved here. They record measurements and the
reasons behind the current design. Script names, option names and paths in them can differ from this repository, and
images they mention were not copied. Current options are in `../worker.py`.

- Overview: [runtime-architecture](runtime-architecture.md), [architecture-map](architecture-map.md)
- Sampling: [transformer-sampling-investigation](transformer-sampling-investigation.md),
  [python-overhead-investigation](python-overhead-investigation.md), [runtime-optimization](runtime-optimization.md),
  [performance-followup](performance-followup.md)
- Decoders: [decoder-investigation](decoder-investigation.md), [shape-decoder-integration](shape-decoder-integration.md)
- Camera: [moge-camera-estimation](moge-camera-estimation.md)
- Mesh: [cgal-hole-filling](cgal-hole-filling.md) (this helper is not part of MeshHarbor),
  [turnip20k-normal-correction](turnip20k-normal-correction.md)
- Validation runs: [validation](validation.md), [1024-validation](1024-validation.md),
  [turnip512-validation](turnip512-validation.md), [turnip20k-validation](turnip20k-validation.md)
