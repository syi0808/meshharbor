"""Mesh simplification and chart clustering in CUDA."""

# The extension needs the libraries that PyTorch loads.
import torch

from . import _C


class CuMesh:
    """A triangle mesh in the memory of the GPU."""

    def __init__(self):
        self.cu_mesh = _C.CuMesh()

    def init(self, vertices, faces):
        """Copy a mesh of float32 vertices and int32 faces."""
        for tensor, dtype in ((vertices, torch.float32), (faces, torch.int32)):
            if tensor.ndim != 2 or tensor.shape[1] != 3 or tensor.dtype != dtype:
                raise ValueError(f"Expected an array of shape (n, 3) and type {dtype}.")
            if not tensor.is_cuda or not tensor.is_contiguous():
                raise ValueError("Expected a contiguous CUDA tensor.")
        self.cu_mesh.init(vertices, faces)

    def read(self):
        """The current vertices and faces."""
        return self.cu_mesh.read()

    def simplify(self, target):
        """Collapse edges until at most `target` faces are left, or no edge can go."""
        count = self.cu_mesh.num_faces()
        threshold = 1e-8
        while count > target:
            # The weights prefer short edges and well-shaped triangles.
            _, left = self.cu_mesh.simplify_step(1e-2, 1e-3, threshold, False)
            if left == count and threshold > 1e3:
                break
            if (count - left) / count < 1e-2:
                threshold *= 10
            count = left

    def remove_degenerate_faces(self):
        """Remove faces without a proper area."""
        self.cu_mesh.remove_degenerate_faces(1e-24, 1e-12)

    def compute_vertex_normals(self):
        self.cu_mesh.compute_vertex_normals()

    def read_vertex_normals(self):
        return self.cu_mesh.read_vertex_normals()

    def compute_charts(
        self,
        threshold_cone_half_angle_rad,
        refine_iterations,
        global_iterations,
        smooth_strength,
        area_penalty_weight=0.1,
        perimeter_area_ratio_weight=0.0001,
    ):
        """Group the faces into charts that can be flattened.

        The last two weights keep charts from growing large and long.
        """
        self.cu_mesh.compute_charts(
            threshold_cone_half_angle_rad,
            refine_iterations,
            global_iterations,
            smooth_strength,
            area_penalty_weight,
            perimeter_area_ratio_weight,
        )

    def read_atlas_charts(self):
        """The charts found by `compute_charts`.

        Returns their number, the chart of each face, the original vertex of each
        chart vertex, the faces in terms of chart vertices, and the offsets where
        the vertices and the faces of each chart begin.
        """
        return self.cu_mesh.read_atlas_charts()
