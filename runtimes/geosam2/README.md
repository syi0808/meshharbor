# GeoSAM2 guided repart

Cuts one part from a model: Studio's **Separate a part**, the CLI, the [REST API](../../docs/rest-api.md#mesh-editing), and MCP use it. `render_views.py` draws the model from 12 sides in Blender. Someone selects one rigid part with clicks on one of these views, and `worker.py` follows the part through all of them with [GeoSAM2](https://github.com/VAST-AI-Research/GeoSAM2). It writes the selected triangles and the rest as two GLB scene nodes that can be moved independently. Both reuse the original geometry, UVs, material, and images. It does not close the cut, rebuild hidden surfaces, find joints, or create an animation.

`geosam2-mlx` runs on Apple Silicon with MLX and `geosam2-cuda` on NVIDIA GPUs with PyTorch. Both read the same [checkpoint](https://huggingface.co/VAST-AI/GeoSAM2/resolve/ba92f5f50418f2fe9af1078448b63176df13b1ee/geosam2.pt) (616 MB) and need no other repository and no compiler.

The model must be one untransformed static mesh with one indexed triangle primitive and embedded resources, with at most 500,000 triangles and 64 MiB. A triangle that no view shows stays in the rest.

## Worker

```sh
python -E -s -B -u worker.py {geosam2-mlx,geosam2-cuda} --checkpoint geosam2.pt \
  --views VIEWS --view 0 --point 512 400 --output split.glb
```

Clicks are pixels in the 1024×1024 view, measured from its upper left corner. Repeat `--point X Y`, or add `--exclude X Y` beside the part, up to 16 clicks. The last line of the output is a report in JSON, or `{"error": …}`. The output must not exist, and a failure does not leave one. The worker never downloads anything.

With `--serve` the worker keeps the model loaded and answers one JSON object per line until its input ends. Its messages go to stderr.

| Request | Answer |
| --- | --- |
| `{"preview": {"views": …, "view": 0, "include": [[512, 400]], "exclude": []}}` | `{"mask": …}`, a PNG file in Base64 with the selected pixels in white and the others transparent |
| `{"separate": {…}, "output": "split.glb"}` | The report of a run without `--serve` |

Looking at a view takes most of the time of a preview. The worker remembers what it saw in all views of the latest model, so only the first click in a view waits for that, and a separation skips the views that had one.

## Files

| Path | Content |
| --- | --- |
| `render_views.py` | Draws the views. It runs in Blender and shares no code with the rest |
| `geosam2/separator.py`, `tracker.py` | From clicks to a mask, to 12 masks, to a GLB |
| `geosam2/views.py`, `glb.py`, `checkpoint.py`, `torch_checkpoint.py` | Read the views, the model, and the weights |
| `geosam2/lift.py` | Labels triangles by the masks of the views that show them, in NumPy |
| `geosam2/torch_network.py`, `mlx_network.py`, `encodings.py`, `config.py` | The network for both backends |

## Views

`render_views.py` needs Blender 4.2 or later. It draws color, normal, and depth pictures of 1024×1024 pixels with the cameras, scale, and file formats of [upstream's renderer](https://github.com/VAST-AI-Research/GeoSAM2/tree/b5de23c60ab487d407b623d394a1614f9714761c#usage), without using its code. View 0 is the front. Transparent and glass materials are drawn solid so that they can be selected, and normal maps are left out of the normal pictures. The engine keeps the views of the last four models in `runtimes/geosam2-managed/views-v1`. To run it by hand:

```sh
blender --background --factory-startup --python runtimes/geosam2/render_views.py -- mesh.glb views
```

The worker expects `mesh.glb` in the directory of the views and cannot check that the pictures show it.

## Origin

| Source | Revision | License | Used for |
| --- | --- | --- | --- |
| [VAST-AI-Research/GeoSAM2](https://github.com/VAST-AI-Research/GeoSAM2) | `b5de23c60ab487d407b623d394a1614f9714761c` | [Apache-2.0](licenses/GeoSAM2-LICENSE.txt), [notice](licenses/GeoSAM2-NOTICE.txt) | The network, which is based on Meta's [SAM 2](https://github.com/facebookresearch/sam2), the order of the views, and the labels of triangles |
| [eisneim/sam2.1_mlx](https://github.com/eisneim/sam2.1_mlx) | `036f2d02a9069871fd2bf47109ff3b522cd222c4` | [Apache-2.0 by its README](licenses/sam2.1_mlx-LICENSE.txt) | The first MLX backend, which `mlx_network.py` replaces and builds on |

`render_views.py` and `glb.py` are MeshHarbor's own. The weights are published under Apache-2.0 too and are not part of this directory.

## What we changed

We maintain this code; it does not follow upstream.

- Only the way from one selected part to labeled triangles is left: no automatic segmentation, label smoothing, renderer, training, video files, multiple objects, or Hydra configuration.
- `torch_network.py` has the modules of `sam2/modeling` for one object in one file. The LoRA adapters are added to the weights when they are loaded.
- `mlx_network.py` has the same modules and methods in MLX. Attention runs in parts and the image encoder block by block, which keeps MLX's peak at about 2 GB.
- `tracker.py` replaces the video predictor. It keeps the published order of views, memories, and object pointers.
- `lift.py` replaces the C++ extension that upstream compiles at run time. It gives the same label for each of 1.2 million random votes and all 243 votes of five labels, also in a tie.
- The erosion and dilation that upstream applies to the masks is left out, because it has no effect there: the pixels that it removes are set again in the next line.
- OpenCV, OpenEXR's OpenCV reader, trimesh, torchvision, and Ninja are not needed, and MLX needs no PyTorch.
- Memories stay in float32. Upstream rounds them to bfloat16. The former worker failed on that for every view but the first.
- **The former MLX backend added the embedding for "no mask" to a given mask.** Upstream does not, and neither does this version.

## Tests

```sh
python -B -m unittest discover -s runtimes/geosam2/tests
```

They need no weights and no network. Install the requirements of `geosam2-mlx` and also `torch==2.15.0` to run all of them: they compare both networks with small random weights.

To update the requirements, edit the `.in` file and run the command at the top of the `.txt` file. MLX 0.33 needs macOS 15 or later.

### With the real model

Upstream's `example/sample_00` (407,657 triangles) with a click at 512, 400, on an Apple M3 Pro:

| | View 0 | View 3 |
| --- | --- | --- |
| GeoSAM2 at the pinned revision, PyTorch on the CPU | 37,673 triangles | not run |
| `torch_network.py` on the CPU, memories rounded to bfloat16 like upstream | the same 37,673 | not run |
| `torch_network.py` on the CPU | 37,679, 24 of all labels differ from upstream | not run |
| `mlx_network.py` | the same 37,679 | 17,562 |
| The former MLX backend | 37,670 | 17,561 with a fix for its error |

92,342 triangles are in no view. All triangles are in the result exactly once.

The engine gave the same 37,679 triangles for view 0, both with the worker that had shown the previews and with a new one. On that Mac, busy with other work, the first preview took 3 to 8 seconds, the next ones in the same view about half a second, and a separation 40 to 56 seconds. With nothing else running and a model of 11,222 triangles, these were 2 seconds, 0.2 seconds, and 17 seconds.

**Not tested: `geosam2-cuda` on an NVIDIA GPU.** Its code ran on the CPU only, and its requirements were resolved for Linux but not installed. Rendering on Linux and Windows has not been tried either.

`render_views.py` was compared with upstream's published views of `sample_00` in Blender 5.1.2 and 4.2.23 on macOS. The cameras, scale, and silhouettes are the same, depth differs only by half-float rounding, and normals by about 0.5 of 255 steps. Colors differ by about 15 steps because Blender's light and exposure do. With the same click, the former MLX backend selected 37,164 triangles from the new views and 37,670 from upstream's, with an overlap (IoU) of 0.935.

For the comparison with other models see [Semantic repart feasibility](../../docs/semantic-repart-feasibility.md).
