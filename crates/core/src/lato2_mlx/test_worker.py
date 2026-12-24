"""Run the worker as a job does, against a stand-in for the pinned upstream checkout."""
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import mlx.core as mx

SOURCE = Path(__file__).resolve().parent
MODULES = sorted(path for path in SOURCE.glob("*.py")
                 if path.name != "worker.py" and not path.name.startswith("test_"))

# Classes and methods that the worker patches, reduced to what the scenarios use.
CLASSES = {
    "background_remover": "BackgroundRemover.__init__", "dino_encoder": "DinoV2Encoder.forward",
    "offset_head": "OffsetHead.forward", "topo_autoencoder": "TopologyConnectionPredictor.forward",
    "trellis_ss": "SSFlowEulerSampler.sample SparseStructureDecoder.forward",
    "vertex_autoencoder": "SparseOccHead.forward", "voxel_encoder": "VoxelFieldConditioner.forward",
    "flow_sampler": "VertFlowEulerCfgSampler.sample TopoFlowEulerSampler.sample",
}
SCRIPT = '''
import argparse, os, torch
from models.flow_sampler import VertFlowEulerCfgSampler

parser = argparse.ArgumentParser()
parser.add_argument("--mesh_dir")
parser.add_argument("--out_dir")
args = parser.parse_args()
scenario = os.path.basename(args.mesh_dir)
layer = torch.nn.Linear(4, 4).to(torch.device("cuda"))
torch.nn.init.ones_(layer.weight)
source = torch.ones(1, 4)
if scenario == "overflow":
    source[0, 0] = 70000.0  # Finite in FP32, infinite in the FP16 Metal input.
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    VertFlowEulerCfgSampler().sample(layer, source)
with torch.autocast("cuda", dtype=torch.bfloat16):
    print("source: only 2 generated vertices; skipping topology.")
if scenario != "skipped":
    open(os.path.join(args.out_dir, "source_pred.obj"), "w").close()
'''


class BundledModules(unittest.TestCase):
    def test_rust_writes_every_module_the_worker_can_import(self):
        rust = (SOURCE.parent / "lato2.rs").read_text(encoding="utf-8")
        bundled = re.findall(r'include_(?:str|bytes)!\("(?:lato2_mlx/)?(\w+\.py)"\)', rust)
        self.assertCountEqual(bundled, ["worker.py", "mlx_fallback.py", *(path.name for path in MODULES)])


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Silicon and Metal")
class WorkerExit(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.job, self.upstream = root / "job", root / "upstream"
        self.output = self.job / "predictions"
        self.output.mkdir(parents=True)
        for path in (SOURCE.parent / "mlx_fallback.py", *MODULES):
            shutil.copy(path, self.job)
        shutil.copy(SOURCE / "worker.py", self.job / "lato2_mlx_worker.py")
        files = {
            "scripts/e2e_inference.py": SCRIPT,
            "models/__init__.py": "",
            "modules/__init__.py": "",
            "modules/sparse/__init__.py": "",
            "modules/sparse/basic.py": "def sparse_batch_broadcast(input, other): ...\n",
            "utils/__init__.py": "",
            "utils/load.py": "def load_latov2_model(cls, checkpoint, device): ...\n",
        }
        for module, members in CLASSES.items():
            files[f"models/{module}.py"] = "".join(textwrap.dedent(f"""
                class {member.split('.')[0]}:
                    def {member.split('.')[1]}(self, model=None, value=None):
                        return model(value) if model else None
            """) for member in members.split())
        for name, text in files.items():
            path = self.upstream / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")

    def run_worker(self, scenario):
        # Importing transformers is slow, and this script does not use it.
        launch = textwrap.dedent("""
            import runpy, sys, types
            sys.modules["transformers"] = types.ModuleType("transformers")
            sys.modules["transformers.modeling_utils"] = types.ModuleType("transformers.modeling_utils")
            sys.argv = sys.argv[1:]
            runpy.run_path(sys.argv[0], run_name="__main__")
        """)
        return subprocess.run(
            [sys.executable, "-I", "-B", "-c", launch, str(self.job / "lato2_mlx_worker.py"),
             str(self.upstream / "scripts/e2e_inference.py"), "--mesh_dir", str(self.job / scenario),
             "--out_dir", str(self.output)],
            capture_output=True, text=True, timeout=120,
        )

    def test_success_needs_a_mesh(self):
        result = self.run_worker("complete")
        self.assertEqual(result.returncode, 0, result.stderr)
        (self.output / "source_pred.obj").unlink()
        result = self.run_worker("skipped")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("skipping topology", result.stdout)
        self.assertEqual(result.stderr.splitlines()[-1], "LATO.2 finished without a mesh. "
                         "The worker output says why it skipped the input.")

    def test_half_precision_overflow_fails_the_stage_by_name(self):
        result = self.run_worker("overflow")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("RuntimeError: LATO.2 vertex flow produced NaN or infinite values", result.stderr)
        self.assertFalse(any(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
