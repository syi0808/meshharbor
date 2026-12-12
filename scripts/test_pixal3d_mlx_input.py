import runpy
import tempfile
import unittest
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] / "crates/core/src/pixal3d_mlx_input.py"))
prepare = helpers["_meshharbor_conditioning_image"]
check_tokens = helpers["_meshharbor_check_tokens"]


class Pixal3dMlxInputTests(unittest.TestCase):
    def test_fixed_resolution_token_limit_is_inclusive(self):
        check_tokens(1, 1)
        check_tokens(3, 4)
        for count in (0, 2):
            with self.assertRaisesRegex(ValueError, f"tokens={count}, limit=1"):
                check_tokens(count, 1)

    @unittest.skipUnless(Image, "Pillow is installed in the MLX runtime")
    def test_transparency_orientation_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.png"
            output = Path(directory) / "result.glb"
            for hidden in (0, 255):
                image = Image.new("RGBA", (3, 1), (hidden, hidden, hidden, 0))
                image.save(path)
                with self.assertRaisesRegex(ValueError, "foreground"):
                    prepare(path, output)
                image.putpixel((0, 0), (200, 100, 50, 255))
                image.putpixel((1, 0), (200, 100, 50, 128))
                exif = image.getexif()
                exif[274] = 6
                image.save(path, exif=exif)
                before = path.read_bytes()
                with Image.open(prepare(path, output)) as prepared:
                    self.assertEqual(prepared.size, (1, 3))
                    self.assertEqual([prepared.getpixel((0, y)) for y in range(3)],
                                     [(200, 100, 50), (100, 50, 25), (0, 0, 0)])
                self.assertEqual(path.read_bytes(), before)
