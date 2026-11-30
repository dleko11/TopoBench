// Count chordless cycles (rings) of length 3..K in an undirected graph.
//
// Every ring is enumerated exactly once, from its lowest-ranked vertex s,
// by extending induced paths s, p1, ..., through vertices ranked above s.
// A new vertex w must not be adjacent to any interior path vertex; if it is
// adjacent to s it closes a ring (counted once per direction by p1 < w) and
// is not extended, since any longer cycle through it would have the chord
// s-w. Vertices are ranked by decreasing degree, so hubs start searches but
// are never expanded mid-path.
//
// Input: binary file of int64 n, int64 m, then m (u, v) int64 pairs with
// u != v (each undirected edge once). Output: counts per length, the
// largest number of rings owned by one vertex (its lowest-ranked vertex),
// and the wall time.
//
//   clang++ -O3 -std=c++17 -pthread count_rings.cpp -o count_rings
//   ./count_rings edges.bin K [threads]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <thread>
#include <vector>

using i64 = int64_t;

struct Graph {
    i64 n = 0;
    std::vector<i64> offset;   // CSR in rank space
    std::vector<int32_t> adj;  // sorted neighbour ranks
    bool adjacent(int32_t a, int32_t b) const {
        // binary search in the shorter list
        i64 da = offset[a + 1] - offset[a], db = offset[b + 1] - offset[b];
        if (db < da) std::swap(a, b);
        return std::binary_search(adj.begin() + offset[a],
                                  adj.begin() + offset[a + 1], b);
    }
};

static Graph load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { std::perror("open"); std::exit(1); }
    i64 n, m;
    if (std::fread(&n, 8, 1, f) != 1 || std::fread(&m, 8, 1, f) != 1) std::exit(1);
    std::vector<i64> edges(2 * m);
    if (std::fread(edges.data(), 8, 2 * m, f) != (size_t)(2 * m)) std::exit(1);
    std::fclose(f);
    std::vector<i64> deg(n, 0);
    for (i64 i = 0; i < 2 * m; ++i) ++deg[edges[i]];
    std::vector<int32_t> order(n);  // rank -> vertex
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int32_t a, int32_t b) { return deg[a] > deg[b]; });
    std::vector<int32_t> rank(n);
    for (i64 r = 0; r < n; ++r) rank[order[r]] = (int32_t)r;
    Graph g;
    g.n = n;
    g.offset.assign(n + 1, 0);
    for (i64 v = 0; v < n; ++v) g.offset[rank[v] + 1] = deg[v];
    for (i64 r = 0; r < n; ++r) g.offset[r + 1] += g.offset[r];
    g.adj.resize(2 * m);
    std::vector<i64> fill(g.offset.begin(), g.offset.end() - 1);
    for (i64 i = 0; i < m; ++i) {
        int32_t a = rank[edges[2 * i]], b = rank[edges[2 * i + 1]];
        g.adj[fill[a]++] = b;
        g.adj[fill[b]++] = a;
    }
    for (i64 r = 0; r < n; ++r)
        std::sort(g.adj.begin() + g.offset[r], g.adj.begin() + g.offset[r + 1]);
    return g;
}

struct Worker {
    const Graph& g;
    int K;
    std::vector<int32_t> mark;  // mark[x] == s + 1  <=>  x adjacent to s
    std::vector<int32_t> path;
    std::vector<i64> count;     // count[len]
    i64 owned = 0, max_owned = 0;
    Worker(const Graph& graph, int k) : g(graph), K(k), mark(graph.n, 0), count(k + 1, 0) {}

    void extend(int32_t s) {
        const int L = (int)path.size();
        const int32_t last = path[L - 1];
        for (i64 e = g.offset[last]; e < g.offset[last + 1]; ++e) {
            const int32_t w = g.adj[e];
            if (w <= s || w == path[L - 2]) continue;
            bool chord = false;
            for (int i = 1; i <= L - 2 && !chord; ++i) chord = g.adjacent(w, path[i]);
            if (chord) continue;
            if (mark[w] == s + 1) {  // closes a ring s, p1, ..., last, w
                if (path[1] < w) { ++count[L + 1]; ++owned; }
                continue;
            }
            if (L + 2 <= K) {
                path.push_back(w);
                extend(s);
                path.pop_back();
            }
        }
    }

    void start(int32_t s) {
        for (i64 e = g.offset[s]; e < g.offset[s + 1]; ++e) mark[g.adj[e]] = s + 1;
        owned = 0;
        for (i64 e = g.offset[s]; e < g.offset[s + 1]; ++e) {
            const int32_t p1 = g.adj[e];
            if (p1 <= s) continue;
            path.assign({s, p1});
            extend(s);
        }
        max_owned = std::max(max_owned, owned);
    }
};

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s edges.bin K [threads]\n", argv[0]); return 1; }
    const int K = std::atoi(argv[2]);
    const unsigned threads = argc > 3 ? (unsigned)std::atoi(argv[3])
                                      : std::max(1u, std::thread::hardware_concurrency());
    const auto t0 = std::chrono::steady_clock::now();
    Graph g = load(argv[1]);
    const auto t1 = std::chrono::steady_clock::now();
    std::atomic<i64> next{0};
    std::vector<Worker*> workers;
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) workers.push_back(new Worker(g, K));
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&, t] {
            for (;;) {
                const i64 s = next.fetch_add(1);
                if (s >= g.n) break;
                workers[t]->start((int32_t)s);
            }
        });
    for (auto& th : pool) th.join();
    const auto t2 = std::chrono::steady_clock::now();
    std::vector<i64> total(K + 1, 0);
    i64 max_owned = 0;
    for (auto* w : workers) {
        for (int l = 0; l <= K; ++l) total[l] += w->count[l];
        max_owned = std::max(max_owned, w->max_owned);
    }
    std::printf("{\"n\": %lld, \"m\": %lld, \"K\": %d, \"threads\": %u",
                (long long)g.n, (long long)(g.adj.size() / 2), K, threads);
    for (int l = 3; l <= K; ++l) std::printf(", \"rings_%d\": %lld", l, (long long)total[l]);
    std::printf(", \"max_owned_by_one_vertex\": %lld, \"load_seconds\": %.2f, \"count_seconds\": %.2f}\n",
                (long long)max_owned,
                std::chrono::duration<double>(t1 - t0).count(),
                std::chrono::duration<double>(t2 - t1).count());
    return 0;
}
