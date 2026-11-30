// Chordless cycles (rings) of length 3..K, enumerated once each from the
// ring's lowest-ranked vertex. Used through ctypes by
// topobench/distributed/rings.py; see there for the contract.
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

extern "C" {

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
