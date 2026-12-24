# Mesh cleanup

The shape decoder writes a sparse dual grid. Triangles extracted from it can lie on top of each other, share an edge three or more times, or meet in a single vertex. Simplification and averaged normals make such places visible as dark spots and flicker. `pixalcuda/topology.py` repairs them before the UV unwrap.

`clean_geometry` runs these steps, and repeats the repair after each simplification pass:

1. Remove triangles without an area and exact duplicates of a triangle. Vertices in the same place are not welded, because they can belong to different sheets.
2. Remove detached components with a very small area. Small parts that are attached stay.
3. Split edges with more than two triangles, and vertices that join separate fans.
4. Turn neighboring triangles the same way.
5. Close small holes that are open in space. Seams that step 3 made are not holes and stay as they are.
6. Isolate triangles that no consistent orientation exists for. They are neither moved nor removed.

`shading_geometry` then computes normals from the angle at each corner, within one fan, and splits them at creases of 75 degrees.

The target number of triangles is a goal for the simplification, not a strict limit. `mesh_cleanup` in `report.json` has the counts of open, nonmanifold and inconsistent edges and of duplicate triangles, before and after.

Cleanup cannot restore detail that the decoder did not produce.
