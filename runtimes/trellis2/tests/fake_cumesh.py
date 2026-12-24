"""Stands in for the CUDA extension, so that the exporter can run on the CPU."""

import math

import fast_simplification
import torch


class CuMesh:
    """The functions that the exporter calls. Makes one chart per face direction."""

    def init(self, vertices, faces):
        assert vertices.is_contiguous() and faces.is_contiguous()
        assert vertices.dtype == torch.float32 and faces.dtype == torch.int32
        self.vertices, self.faces = vertices, faces

    def simplify(self, target):
        if target < len(self.faces):
            vertices, faces = fast_simplification.simplify(
                self.vertices.numpy(), self.faces.numpy(), 1 - target / len(self.faces)
            )
            self.vertices = torch.from_numpy(vertices).float().contiguous()
            self.faces = torch.from_numpy(faces).int().contiguous()

    def remove_degenerate_faces(self):
        pass

    def _normals(self):
        a, b, c = self.vertices[self.faces.long()].unbind(dim=1)
        return torch.linalg.cross(b - a, c - a)

    def compute_charts(self, **options):
        assert options["threshold_cone_half_angle_rad"] == math.radians(90)
        normals = self._normals()
        side = normals.abs().argmax(dim=1)
        self.charts = side * 2 + (normals[torch.arange(len(normals)), side] > 0)

    def read_atlas_charts(self):
        origins, faces, vertex_offsets, face_offsets = [], [], [0], [0]
        for chart in torch.unique(self.charts):
            used, local = torch.unique(self.faces[self.charts == chart], return_inverse=True)
            faces.append(local.reshape(-1, 3) + vertex_offsets[-1])
            origins.append(used)
            vertex_offsets.append(vertex_offsets[-1] + len(used))
            face_offsets.append(face_offsets[-1] + len(local.reshape(-1, 3)))
        offsets = torch.tensor(vertex_offsets), torch.tensor(face_offsets)
        return len(faces), self.charts, torch.cat(origins), torch.cat(faces).int(), *offsets

    def read(self):
        return self.vertices, self.faces

    def compute_vertex_normals(self):
        normals = self._normals().repeat_interleave(3, dim=0)
        total = torch.zeros_like(self.vertices).index_add(0, self.faces.long().flatten(), normals)
        self.normals = torch.nn.functional.normalize(total, dim=1)

    def read_vertex_normals(self):
        return self.normals
