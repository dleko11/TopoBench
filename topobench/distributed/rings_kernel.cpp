// Lifting kernels used through ctypes (see topobench/distributed/rings.py):
//
// * chordless cycles (rings) of length 3..K, enumerated once each from the
//   ring's lowest-ranked vertex;
// * k-cliques, enumerated once each in increasing rank order (the first
//   vertex is the lowest-ranked one).
//
// The search from a start s extends induced paths s, p1, p2, ... through
// vertices ranked above s. A new vertex w must not be adjacent to an
// interior path vertex (that would be a chord). If w is adjacent to s it
// closes a ring, written once per direction (rank of p1 below rank of w),
// and is not extended: any longer cycle through it would have the chord
// s-w. Ranks only fix the owner and the search order; ranking hubs first
// keeps them out of path interiors.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

using i64 = int64_t;

namespace {

struct Graph {
    const i64* offset;
    const i64* adj;  // neighbours of each vertex, sorted by id
    const i64* rank;
    int K;

    bool adjacent(i64 a, i64 b) const {
        if (offset[b + 1] - offset[b] < offset[a + 1] - offset[a]) std::swap(a, b);
        return std::binary_search(adj + offset[a], adj + offset[a + 1], b);
    }
};

struct Walker {
    const Graph& g;
    std::vector<i64> mark;  // mark[x] == stamp  <=>  x adjacent to the start
    std::vector<i64> path;
    i64 stamp = 0;
    i64 found = 0;
    i64* out = nullptr;  // list mode: rows of K vertex ids, padded with -1

    Walker(const Graph& graph, i64 n) : g(graph), mark(n, 0) {}

    void extend(i64 s) {
        const int L = (int)path.size();
        const i64 last = path[L - 1];
        for (i64 e = g.offset[last]; e < g.offset[last + 1]; ++e) {
            const i64 w = g.adj[e];
            if (g.rank[w] <= g.rank[s] || w == path[L - 2]) continue;
            bool chord = false;
            for (int i = 1; i <= L - 2 && !chord; ++i) chord = g.adjacent(w, path[i]);
            if (chord) continue;
            if (mark[w] == stamp) {
                if (g.rank[path[1]] < g.rank[w]) {
                    if (out) {
                        i64* row = out + found * g.K;
                        for (int i = 0; i < L; ++i) row[i] = path[i];
                        row[L] = w;
                        for (int i = L + 1; i < g.K; ++i) row[i] = -1;
                    }
                    ++found;
                }
                continue;
            }
            if (L + 2 <= g.K) {
                path.push_back(w);
                extend(s);
                path.pop_back();
            }
        }
    }

    i64 run(i64 s, i64 start_stamp, i64* row_out) {
        stamp = start_stamp;
        found = 0;
        out = row_out;
        for (i64 e = g.offset[s]; e < g.offset[s + 1]; ++e) mark[g.adj[e]] = stamp;
        for (i64 e = g.offset[s]; e < g.offset[s + 1]; ++e) {
            const i64 p1 = g.adj[e];
            if (g.rank[p1] <= g.rank[s]) continue;
            path.assign({s, p1});
            extend(s);
        }
        return found;
    }
};

template <class Body>
void parallel_over(i64 count, int threads, Body body) {
    threads = std::max(1, threads);
    std::atomic<i64> next{0};
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for (;;) {
                const i64 i = next.fetch_add(1);
                if (i >= count) break;
                body(t, i);
            }
        });
    for (auto& th : pool) th.join();
}

}  // namespace

struct CliqueWalker {
    const Graph& g;
    int k;
    std::vector<std::vector<i64>> candidates;  // per depth
    std::vector<i64> clique;
    i64 found = 0;
    i64* out = nullptr;

    CliqueWalker(const Graph& graph, int size)
        : g(graph), k(size), candidates(size + 1), clique(size) {}

    // candidates[depth] holds vertices adjacent to clique[0..depth-1] and
    // ranked above clique[depth-1].
    void grow(int depth) {
        const std::vector<i64>& pool = candidates[depth];
        if (depth == k - 1) {
            for (i64 w : pool) {
                if (out) {
                    i64* row = out + found * k;
                    for (int i = 0; i < k - 1; ++i) row[i] = clique[i];
                    row[k - 1] = w;
                }
                ++found;
            }
            return;
        }
        std::vector<i64>& next = candidates[depth + 1];
        for (i64 v : pool) {
            clique[depth] = v;
            next.clear();
            for (i64 w : pool)
                if (g.rank[w] > g.rank[v] && g.adjacent(v, w)) next.push_back(w);
            if (!next.empty() || depth + 1 == k) grow(depth + 1);
        }
    }

    i64 run(i64 s, i64* row_out) {
        found = 0;
        out = row_out;
        clique[0] = s;
        std::vector<i64>& first = candidates[1];
        first.clear();
        for (i64 e = g.offset[s]; e < g.offset[s + 1]; ++e)
            if (g.rank[g.adj[e]] > g.rank[s]) first.push_back(g.adj[e]);
        if (k == 1) {
            if (out) out[0] = s;
            return 1;
        }
        grow(1);
        return found;
    }
};

extern "C" {

// counts[i] = number of k-cliques whose lowest-ranked vertex is starts[i].
i64 cliques_count(i64 n, const i64* offset, const i64* adj, const i64* rank, int k,
                  const i64* starts, i64 n_starts, i64* counts, int threads) {
    (void)n;
    const Graph g{offset, adj, rank, k};
    std::vector<CliqueWalker> walkers;
    for (int t = 0; t < std::max(1, threads); ++t) walkers.emplace_back(g, k);
    parallel_over(n_starts, threads, [&](int t, i64 i) {
        counts[i] = walkers[t].run(starts[i], nullptr);
    });
    i64 total = 0;
    for (i64 i = 0; i < n_starts; ++i) total += counts[i];
    return total;
}

// Writes the k-cliques of starts[i] (k ids per row) from row positions[i].
void cliques_list(i64 n, const i64* offset, const i64* adj, const i64* rank, int k,
                  const i64* starts, i64 n_starts, const i64* positions, i64* out,
                  int threads) {
    (void)n;
    const Graph g{offset, adj, rank, k};
    std::vector<CliqueWalker> walkers;
    for (int t = 0; t < std::max(1, threads); ++t) walkers.emplace_back(g, k);
    parallel_over(n_starts, threads, [&](int t, i64 i) {
        walkers[t].run(starts[i], out + positions[i] * k);
    });
}

// counts[i] = number of rings owned by starts[i]; returns their sum.
i64 rings_count(i64 n, const i64* offset, const i64* adj, const i64* rank, int K,
                const i64* starts, i64 n_starts, i64* counts, int threads) {
    const Graph g{offset, adj, rank, K};
    std::vector<Walker> walkers;
    for (int t = 0; t < std::max(1, threads); ++t) walkers.emplace_back(g, n);
    parallel_over(n_starts, threads, [&](int t, i64 i) {
        counts[i] = walkers[t].run(starts[i], i + 1, nullptr);
    });
    i64 total = 0;
    for (i64 i = 0; i < n_starts; ++i) total += counts[i];
    return total;
}

// Writes the rings of starts[i] from row positions[i] of out (K columns).
void rings_list(i64 n, const i64* offset, const i64* adj, const i64* rank, int K,
                const i64* starts, i64 n_starts, const i64* positions, i64* out,
                int threads) {
    const Graph g{offset, adj, rank, K};
    std::vector<Walker> walkers;
    for (int t = 0; t < std::max(1, threads); ++t) walkers.emplace_back(g, n);
    parallel_over(n_starts, threads, [&](int t, i64 i) {
        walkers[t].run(starts[i], i + 1, out + positions[i] * K);
    });
}

}  // extern "C"
