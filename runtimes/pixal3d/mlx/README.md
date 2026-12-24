# Pixal3D on MLX

Image to textured 3D on Apple Silicon. This is MeshHarbor's own runtime: the engine embeds everything here except
`docs/` and `tests/`, writes it next to the managed environment, and starts `worker.py`. Nothing here is fetched from
another repository.

- `worker.py` is the only entry point. `worker.py --help` lists its options.
- `check.py pixal3d-mlx` checks an installed environment without weights.
- `pixalmlx/` holds the pipeline, the models and the mesh and texture export.
- `moge_mlx/` is MoGe-2, which estimates the field of view with `--moge`.
- `requirements/pixal3d-mlx.in` names the direct packages. `pixal3d-mlx.txt` is resolved from it with the command at
  its top and `MACOSX_DEPLOYMENT_TARGET=15.0`, because MLX 0.33 needs macOS 15.
- [`docs/behavior.md`](docs/behavior.md) explains sampling, reuse and limits. The [other documents](docs/README.md) are
  measurements and investigations from the port's development.

## Origin

| Part | From | License |
|---|---|---|
| `pixalmlx/`, `docs/`, `tests/` | [`syi0808/pixal3d-mlx`](https://github.com/syi0808/pixal3d-mlx) at `3a832ebf5f346a7eafb1ba40ca2926cfbd0bb2d6`, itself based on [`lyonsno/pixal3d-mlx`](https://github.com/lyonsno/pixal3d-mlx) | MIT, `licenses/pixal3d-mlx-LICENSE` and `licenses/lyonsno-pixal3d-mlx-LICENSE` |
| `moge_mlx/` | [`lyonsno/moge-mlx`](https://github.com/lyonsno/moge-mlx) at `ffc971973f931655fdfa1eee01b9116b4e046182` | MIT as stated in its `pyproject.toml` and README; it has no license file |

The port contains work derived from Pixal3D, DINOv3, NAF, MoGe, TRELLIS.2, `trellis-mac`, `trellis2-apple` and
`Pixal3D-mac`. Their notices are in `licenses/`. The DINOv3 license is not an open source license, and the terms of the
model weights are separate.

## What changed here

- The engine's former run-time patches are part of the source: transformer kernels, paired guidance, sample caches,
  input preparation and export.
- Mesh cleanup and UV unwrapping run in a second process while the GPU samples the texture. In a run at 512, decoding the
  shape and writing the GLB took 10 seconds instead of 16. The whole run takes about 250 seconds on an Apple M3 Pro, nearly
  all of it sampling, and did not become measurably faster.
- `--guidance-reuse` computes the guidance pass only on every n-th step.
- `--moge` works without PyTorch, and samples the points in the way MoGe does.
- The NAF checkpoint is read directly, without a separate conversion.
- Not kept: the web page, the server, benchmarks and the CGAL helper. CGAL's license does not fit this project.

## Tests

```sh
uv venv --python 3.13 /tmp/pixal3d-mlx
uv pip install --python /tmp/pixal3d-mlx/bin/python -r requirements/pixal3d-mlx.txt pytest
/tmp/pixal3d-mlx/bin/python -m pytest tests
```

The tests need Apple Silicon but no weights. One more runs with `MESHHARBOR_PIXAL3D_WEIGHTS_DIR` set to the directory of
the model files.
