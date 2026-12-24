//! Checks that triangles or quads form a closed, oriented 2-manifold.

use std::collections::HashMap;

/// How many faces use each edge, and whether they traverse it both ways.
#[derive(Default)]
pub(crate) struct EdgeUses(HashMap<(u32, u32), (u8, i8)>);

impl EdgeUses {
    /// Returns `false` if an edge now belongs to more than two faces.
    #[must_use]
    pub(crate) fn add_face<const N: usize>(&mut self, face: &[u32; N]) -> bool {
        (0..N).all(|corner| {
            let (from, to) = (face[corner], face[(corner + 1) % N]);
            let (count, winding) = self.0.entry((from.min(to), from.max(to))).or_default();
            *count = count.saturating_add(1);
            *winding += if from < to { 1 } else { -1 };
            *count <= 2
        })
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.0.values().all(|(count, _)| *count == 2)
    }

    /// Whether the two faces of every edge of a closed mesh agree on a side.
    pub(crate) fn is_oriented(&self) -> bool {
        self.0.values().all(|(_, winding)| *winding == 0)
    }

    /// Edges that belong to a single face.
    pub(crate) fn boundary(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.0
            .iter()
            .filter(|(_, (count, _))| *count == 1)
            .map(|(edge, _)| *edge)
    }
}

/// Whether the faces around every vertex of a closed mesh form a single fan.
pub(crate) fn vertices_are_manifold<const N: usize>(faces: &[[u32; N]], vertices: usize) -> bool {
    let mut links = vec![Vec::<(u32, u32)>::new(); vertices];
    for face in faces {
        for corner in 0..N {
            let (previous, next) = (face[(corner + N - 1) % N], face[(corner + 1) % N]);
            links[face[corner] as usize].extend([(previous, next), (next, previous)]);
        }
    }

    for link in &mut links {
        if link.len() < 6 || !link.len().is_multiple_of(2) {
            return false;
        }
        link.sort_unstable();

        let mut unique_neighbors = 0;
        let mut position = 0;
        while position < link.len() {
            let neighbor = link[position].0;
            let start = position;
            while position < link.len() && link[position].0 == neighbor {
                position += 1;
            }
            if position - start != 2 {
                return false;
            }
            unique_neighbors += 1;
        }

        let start = link[0].0;
        let mut previous = u32::MAX;
        let mut current = start;
        let mut visited = 0;
        loop {
            if visited >= unique_neighbors {
                return false;
            }
            let offset = link.partition_point(|(neighbor, _)| *neighbor < current);
            if offset + 1 >= link.len() || link[offset].0 != current {
                return false;
            }
            let next = if link[offset].1 != previous {
                link[offset].1
            } else {
                link[offset + 1].1
            };
            previous = current;
            current = next;
            visited += 1;
            if current == start {
                break;
            }
        }
        if visited != unique_neighbors {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_surfaces_need_shared_edges_and_one_fan_per_vertex() {
        let tetrahedron = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let edges = |faces: &[[u32; 3]]| {
            let mut edges = EdgeUses::default();
            assert!(faces.iter().all(|face| edges.add_face(face)));
            edges
        };
        let closed = edges(&tetrahedron);
        assert!(closed.is_closed() && closed.is_oriented());
        assert_eq!(closed.boundary().count(), 0);
        assert!(vertices_are_manifold(&tetrahedron, 4));

        let open = edges(&tetrahedron[..3]);
        assert!(!open.is_closed());
        assert_eq!(open.boundary().count(), 3);

        let mut flipped = tetrahedron;
        flipped[3].reverse();
        let flipped = edges(&flipped);
        assert!(flipped.is_closed() && !flipped.is_oriented());

        // A second tetrahedron that touches the first at vertex 0 only.
        let pinched =
            tetrahedron.map(|face| face.map(|index| if index == 0 { 0 } else { index + 3 }));
        let pinched = [tetrahedron, pinched].concat();
        assert!(edges(&pinched).is_closed());
        assert!(!vertices_are_manifold(&pinched, 7));

        let mut crowded = edges(&tetrahedron);
        assert!(!crowded.add_face(&[0, 1, 2]));
    }

    #[test]
    fn quads_use_the_same_checks() {
        let cube = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ];
        let mut edges = EdgeUses::default();
        assert!(cube.iter().all(|face| edges.add_face(face)));
        assert!(edges.is_closed() && edges.is_oriented());
        assert!(vertices_are_manifold(&cube, 8));
        assert!(!vertices_are_manifold(&cube, 9));
    }
}
