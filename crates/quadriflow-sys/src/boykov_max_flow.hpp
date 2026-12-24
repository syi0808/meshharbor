//  Copyright (c) 2006, Stephan Diederich
//
//  Distributed under the Boost Software License, Version 1.0.
//  (See accompanying file BOOST-LICENSE_1_0.txt or copy at
//  http://www.boost.org/LICENSE_1_0.txt)

// The Boykov-Kolmogorov maximum flow from Boost.Graph 1.92, rewritten for the one
// graph type that QuadriFlow builds. This removes Boost's headers from the build.
//
// A graph has many maximum flows, and the one that is found decides the edges of
// the quad mesh. So this visits vertices and arcs in the same order as Boost does:
// change the order here only on purpose.

#ifndef MESHHARBOR_BOYKOV_MAX_FLOW_HPP
#define MESHHARBOR_BOYKOV_MAX_FLOW_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <queue>
#include <vector>

namespace meshharbor {

class BoykovMaxFlow {
   public:
    // Arcs are added in pairs, so the reverse of arc `a` is `a ^ 1`.
    struct Arc {
        int target;
        int capacity;
        int residual;
    };
    std::vector<Arc> arcs;

    void resize(int vertex_count) { vertices.resize(vertex_count); }

    void add_edge(int x, int y, int capacity, int reverse_capacity) {
        const int arc = static_cast<int>(arcs.size());
        arcs.push_back({y, capacity, capacity});
        arcs.push_back({x, reverse_capacity, reverse_capacity});
        vertices[x].out.push_back(arc);
        vertices[y].out.push_back(arc ^ 1);
    }

    // The flow goes from the first vertex to the last one. Call this once.
    int compute() {
        assert(vertices.size() >= 2);
        source = 0;
        sink = static_cast<int>(vertices.size()) - 1;
        vertices[source].tree = SOURCE;
        vertices[sink].tree = SINK;
        vertices[source].time = vertices[sink].time = 1;
        augment_direct_paths();
        for (int arc = grow(); arc != NO_ARC; arc = grow()) {
            ++time;
            augment(arc);
            adopt();
        }
        return flow;
    }

   private:
    enum Tree { FREE, SOURCE, SINK };
    enum { NO_ARC = -1, NO_VERTEX = -1 };

    struct Vertex {
        std::vector<int> out;
        Tree tree = FREE;
        // The arc to the parent, in the direction of the flow: it leads to this
        // vertex in the source tree, and away from it in the sink tree.
        int parent_arc = NO_ARC;
        bool active = false;
        long distance = 0;
        long time = 0;
    };

    int origin(int arc) const { return arcs[arc ^ 1].target; }

    // An arc out of a vertex, or its reverse: the one that carries flow from the vertex
    // to a child, and from a parent to the vertex. The sink tree grows against the flow.
    static int child_arc(Tree tree, int out_arc) { return tree == SOURCE ? out_arc : out_arc ^ 1; }
    static int parent_arc(Tree tree, int out_arc) { return tree == SOURCE ? out_arc ^ 1 : out_arc; }

    int parent(int vertex) const {
        const Vertex& v = vertices[vertex];
        return v.tree == SOURCE ? origin(v.parent_arc) : arcs[v.parent_arc].target;
    }

    void attach(int vertex, int arc, long distance, long at_time) {
        Vertex& v = vertices[vertex];
        assert(arcs[arc].residual > 0);
        v.parent_arc = arc;
        v.distance = distance;
        v.time = at_time;
    }

    void activate(int vertex) {
        if (vertices[vertex].active) {
            if (last_grown == vertex) last_grown = NO_VERTEX;
            return;
        }
        vertices[vertex].active = true;
        active.push(vertex);
    }

    // Saturates source->sink and source->vertex->sink before the search starts.
    void augment_direct_paths() {
        for (int from_source : vertices[source].out) {
            const int vertex = arcs[from_source].target;
            int& source_residual = arcs[from_source].residual;
            if (vertex == sink) {
                flow += source_residual;
                source_residual = 0;
                continue;
            }
            const std::vector<int>& out = vertices[vertex].out;
            const auto to_sink = std::find_if(
                out.begin(), out.end(), [&](int arc) { return arcs[arc].target == sink; });
            if (to_sink != out.end()) {
                int& sink_residual = arcs[*to_sink].residual;
                if (source_residual > sink_residual) {
                    vertices[vertex].tree = SOURCE;
                    activate(vertex);
                    attach(vertex, from_source, 1, 1);
                    flow += sink_residual;
                    source_residual -= sink_residual;
                    sink_residual = 0;
                } else if (sink_residual > 0) {
                    vertices[vertex].tree = SINK;
                    activate(vertex);
                    attach(vertex, *to_sink, 1, 1);
                    flow += source_residual;
                    sink_residual -= source_residual;
                    source_residual = 0;
                }
            } else if (source_residual) {
                vertices[vertex].tree = SOURCE;
                attach(vertex, from_source, 1, 1);
                activate(vertex);
            }
        }
        for (int from_sink : vertices[sink].out) {
            const int to_sink = from_sink ^ 1;
            const int vertex = arcs[from_sink].target;
            if (arcs[to_sink].residual) {
                vertices[vertex].tree = SINK;
                attach(vertex, to_sink, 1, 1);
                activate(vertex);
            }
        }
    }

    // Grows both trees until they touch. Returns the arc from the source tree to the
    // sink tree, or NO_ARC when the flow is at its maximum.
    int grow() {
        while (!active.empty()) {
            const int current = active.front();
            const Vertex& v = vertices[current];
            if (v.parent_arc == NO_ARC && current != source && current != sink) {
                active.pop();
                vertices[current].active = false;
                continue;
            }
            assert(v.tree != FREE);
            if (current != last_grown) {
                last_grown = current;
                next_arc = 0;
            }
            for (; next_arc < v.out.size(); ++next_arc) {
                const int arc = child_arc(v.tree, v.out[next_arc]);
                if (arcs[arc].residual <= 0) continue;
                const int other = arcs[v.out[next_arc]].target;
                Vertex& o = vertices[other];
                if (o.tree == FREE) {
                    o.tree = v.tree;
                    attach(other, arc, v.distance + 1, v.time);
                    activate(other);
                } else if (o.tree != v.tree) {
                    return arc;
                } else if (o.time <= v.time && o.distance > v.distance + 1) {
                    attach(other, arc, v.distance + 1, v.time);
                }
            }
            active.pop();
            vertices[current].active = false;
            last_grown = NO_VERTEX;
        }
        return NO_ARC;
    }

    void push(int arc, int amount) {
        arcs[arc].residual -= amount;
        arcs[arc ^ 1].residual += amount;
        assert(arcs[arc].residual >= 0);
    }

    // Pushes flow through the found path. Vertices whose parent arc is now full
    // become orphans.
    void augment(int connecting) {
        const int ends[] = {origin(connecting), arcs[connecting].target};
        const int roots[] = {source, sink};
        int amount = arcs[connecting].residual;
        for (int side = 0; side < 2; ++side)
            for (int vertex = ends[side]; vertex != roots[side]; vertex = parent(vertex))
                amount = std::min(amount, arcs[vertices[vertex].parent_arc].residual);
        push(connecting, amount);
        for (int side = 0; side < 2; ++side) {
            for (int vertex = ends[side]; vertex != roots[side];) {
                const int next = parent(vertex);
                push(vertices[vertex].parent_arc, amount);
                if (arcs[vertices[vertex].parent_arc].residual == 0) {
                    vertices[vertex].parent_arc = NO_ARC;
                    orphans.push_back(vertex);
                }
                vertex = next;
            }
        }
        flow += amount;
    }

    // Finds a new parent for every orphan, or takes the orphan out of its tree.
    void adopt() {
        while (!orphans.empty() || !child_orphans.empty()) {
            int current;
            if (child_orphans.empty()) {
                current = orphans.back();
                orphans.pop_back();
            } else {
                current = child_orphans.front();
                child_orphans.pop();
            }
            Vertex& v = vertices[current];
            const int root = v.tree == SOURCE ? source : sink;
            long shortest = std::numeric_limits<long>::max();
            int best = NO_ARC;
            for (int out : v.out) {
                const int arc = parent_arc(v.tree, out);
                const int other = arcs[out].target;
                if (arcs[arc].residual > 0 && vertices[other].tree == v.tree &&
                    reaches_root(other, root) && vertices[other].distance < shortest) {
                    shortest = vertices[other].distance;
                    best = arc;
                }
            }
            if (best != NO_ARC) {
                attach(current, best, shortest + 1, time);
                continue;
            }
            v.time = 0;
            for (int out : v.out) {
                const int other = arcs[out].target;
                if (vertices[other].tree != v.tree || other == root) continue;
                if (arcs[parent_arc(v.tree, out)].residual > 0) activate(other);
                if (vertices[other].parent_arc != NO_ARC && parent(other) == current) {
                    vertices[other].parent_arc = NO_ARC;
                    child_orphans.push(other);
                }
            }
            v.tree = FREE;
        }
    }

    // Follows the parents of `vertex`. If they lead to the root, stores the distance of
    // each one and marks it as checked in this round.
    bool reaches_root(int vertex, int root) {
        long distance = 0;
        int current = vertex;
        while (true) {
            if (vertices[current].time == time) {
                distance += vertices[current].distance;
                break;
            }
            if (current == root) {
                vertices[root].time = time;
                break;
            }
            if (vertices[current].parent_arc == NO_ARC) return false;
            current = parent(current);
            ++distance;
        }
        for (current = vertex; vertices[current].time != time; current = parent(current)) {
            vertices[current].distance = distance--;
            vertices[current].time = time;
        }
        return true;
    }

    std::vector<Vertex> vertices;
    int source = 0;
    int sink = 0;
    int flow = 0;
    long time = 1;
    std::queue<int> active;
    std::vector<int> orphans;
    std::queue<int> child_orphans;
    int last_grown = NO_VERTEX;
    std::size_t next_arc = 0;
};

}  // namespace meshharbor

#endif
