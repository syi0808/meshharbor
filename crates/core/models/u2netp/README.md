# U²-Net, small variant

`u2netp.onnx` finds the subject of a picture for the `image.matte` operation (`crates/core/src/matte.rs`). It is embedded in the program, so background removal works without a download, Python, or a GPU. It is the only model file in this repository; see [CONTRIBUTING.md](../../../../CONTRIBUTING.md#open-a-pull-request).

| | |
| --- | --- |
| Model | U²-Netp by Xuebin Qin and others, from [xuebinqin/U-2-Net](https://github.com/xuebinqin/U-2-Net), Apache-2.0 ([LICENSE](LICENSE)) |
| ONNX export | [danielgatis/rembg](https://github.com/danielgatis/rembg), release `v0.0.0`, `u2netp.onnx`, MIT ([LICENSE-rembg](LICENSE-rembg)) |
| Size | 4,574,861 bytes, 1.1 million parameters |
| SHA-256 | `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` |
| Input | `[1, 3, 320, 320]`, RGB divided by the brightest value, then normalized with the ImageNet mean and deviation |
| Output used | The first of seven, `[1, 1, 320, 320]`, from 0 to 1 |

The file is unchanged from that release. Its MD5, `8e83ca70e441ab06c318d82300c84806`, is the one that rembg checks. Its weights were compared with `u2netp.pth`, which the authors' README links (SHA-256 `e7567cde013fb64813973ce6e1ecc25a80c05c3ca7adbc5a54f3c3d90991b854`): all 119 convolutions match after folding in the batch normalization, with a relative difference of at most 2.2e-7.
