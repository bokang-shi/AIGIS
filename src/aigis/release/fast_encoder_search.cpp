// Unified exact Phase XV CPU search. Inputs use the archived 16-row
// interleave and the active/weak CSR incidence in CandidateStack. A ligand
// may contribute to many targets, but its five overlaps are computed once.
// Build without fast-math. Mean Dice must be summed in view order, and
// top-k selection uses the sum before the historical float32 factor of 1/5.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <thread>
#include <utility>
#include <vector>
#ifdef __AVX512VPOPCNTDQ__
#include <immintrin.h>
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

namespace {
using Word = uint64_t;
using Score = std::pair<float, int>;
constexpr int VIEWS = 5, WORDS = 32, LANES = 16, TARGETS = 2637;
constexpr int Q = 4, MORGAN = 32;

struct Top {
    int limit;
    std::vector<Score> items;
    explicit Top(int k) : limit(k) { items.reserve(k); }

    void offer(Score z) {
        if (static_cast<int>(items.size()) == limit) {
            if (z <= items.front()) return;
            std::pop_heap(items.begin(), items.end(), std::greater<Score>());
            items.pop_back();
        }
        items.push_back(z);
        std::push_heap(items.begin(), items.end(), std::greater<Score>());
    }
    void write(int *idx, float *scores, float scale) {
        std::sort(items.begin(), items.end(), std::greater<Score>());
        for (size_t i = 0; i < items.size(); ++i) {
            idx[i] = -items[i].second;
            scores[i] = items[i].first * scale;
        }
    }
};

struct Target {
    float peak = 0, second = 0, morgan = 0;
    void add(float x, float m) {
        second = std::max(second, std::min(peak, x));
        peak = std::max(peak, x);
        morgan = std::max(morgan, m);
    }
};

struct Result {
    Top average, morgan;
    float tanimoto = 0;
    std::vector<Target> groups;
    explicit Result(int k) : average(k), morgan(MORGAN), groups(2 * TARGETS) {}
    void merge(const Result& b) {
        for (auto z : b.average.items) average.offer(z);
        for (auto z : b.morgan.items) morgan.offer(z);
        tanimoto = std::max(tanimoto, b.tanimoto);
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto& g = b.groups[i];
            groups[i].add(g.peak, g.morgan);
            groups[i].second = std::max(groups[i].second, g.second);
        }
    }
};

// Four actual queries reuse each loaded reference tile. Only present queries
// execute. Each last partial tile still has the original 16 physical lanes.
template<int N>
void scan(int begin, int end, int stride, const Word *qb, const Word *rb,
          const float *qc, const float *rc, const int *ptr, const int16_t *keys,
          Result *result) {
    for (int j = begin; j < end; j += LANES) {
        alignas(64) float total[N][LANES] = {}, first[N][LANES];
        for (int f = 0; f < VIEWS; ++f) {
            const auto base = static_cast<size_t>(f) * stride + j;
            const Word *ref = rb + base * WORDS;
#ifdef __AVX512VPOPCNTDQ__
            __m512i lo[N], hi[N];
            for (int i = 0; i < N; ++i) lo[i] = hi[i] = _mm512_setzero_si512();
            for (int w = 0; w < WORDS; ++w) {
                const __m512i a = _mm512_loadu_si512(ref + w * LANES);
                const __m512i b = _mm512_loadu_si512(ref + w * LANES + 8);
                for (int i = 0; i < N; ++i) {
                    const __m512i bits = _mm512_set1_epi64(qb[(i * VIEWS + f) * WORDS + w]);
                    lo[i] = _mm512_add_epi64(lo[i], _mm512_popcnt_epi64(_mm512_and_si512(a, bits)));
                    hi[i] = _mm512_add_epi64(hi[i], _mm512_popcnt_epi64(_mm512_and_si512(b, bits)));
                }
            }
            for (int i = 0; i < N; ++i) {
                const __m512i counts = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm512_cvtepi64_epi32(lo[i])),
                    _mm512_cvtepi64_epi32(hi[i]), 1);
                const __m512 hits = _mm512_cvtepi32_ps(counts);
                const __m512 mass = _mm512_add_ps(_mm512_loadu_ps(rc + base),
                                                  _mm512_set1_ps(qc[i * VIEWS + f]));
                const __m512 one = _mm512_set1_ps(1.f);
                const __m512 dice = _mm512_div_ps(_mm512_add_ps(hits, hits), _mm512_max_ps(one, mass));
                if (!f) {
                    _mm512_store_ps(first[i], dice);
                    const __m512 tan = _mm512_div_ps(hits, _mm512_max_ps(one, _mm512_sub_ps(mass, hits)));
                    const auto valid = static_cast<__mmask16>((1u << std::min(LANES, end - j)) - 1);
                    result[i].tanimoto = std::max(result[i].tanimoto, _mm512_mask_reduce_max_ps(valid, tan));
                }
                _mm512_store_ps(total[i], _mm512_add_ps(_mm512_load_ps(total[i]), dice));
            }
#else
            for (int i = 0; i < N; ++i) {
                const Word *q = qb + (i * VIEWS + f) * WORDS;
                for (int lane = 0; lane < LANES; ++lane) {
                    int hits = 0;
                    for (int w = 0; w < WORDS; ++w)
                        hits += __builtin_popcountll(q[w] & ref[w * LANES + lane]);
                    const float mass = qc[i * VIEWS + f] + rc[base + lane];
                    const float dice = (2.f * hits) / std::max(1.f, mass);
                    if (!f && j + lane < end) {
                        first[i][lane] = dice;
                        result[i].tanimoto = std::max(result[i].tanimoto, hits / std::max(1.f, mass - hits));
                    }
                    total[i][lane] += dice;
                }
            }
#endif
        }
        for (int i = 0; i < N; ++i) {
            auto& r = result[i];
            for (int lane = 0; lane < LANES && j + lane < end; ++lane) {
                int id = j + lane;
                float value = total[i][lane], m = first[i][lane];
                // Larger score, then smaller ligand ID, including at the boundary.
                r.average.offer({value, -id});
                r.morgan.offer({m, -id});
                for (int pos = ptr[id]; pos < ptr[id + 1]; ++pos) {
                    int t = keys[pos];
                    r.groups[t >= 0 ? t : TARGETS - t - 1].add(value, m);
                }
            }
        }
    }
}
}

extern "C" EXPORT int search_five(
    int nq, int nr, int k, int threads,
    const Word *qb, const Word *rb, const float *qc, const float *rc,
    const int *ptr, const int16_t *keys,
    int *index, float *scores, float *nearest, float *groups) try {
    if (nq < 1 || nq > 160 || nr < k || nr > 2000000 ||
        (k != 128 && k != 192) || threads < 1 || threads > 64) return 1;
    const int tiles = (nr + LANES - 1) / LANES;
    const int blocks = (nq + Q - 1) / Q;
    const int shards = std::min(tiles, (threads + blocks - 1) / blocks);
    std::vector<Result> results;
    results.reserve(nq * shards);
    for (int i = 0; i < nq * shards; ++i) results.emplace_back(k);

    auto task = [&](int s) {
        const int part = s % shards, j = (s / shards) * Q;
        const int begin = (tiles * part / shards) * LANES;
        const int end = std::min(nr, (tiles * (part + 1) / shards) * LANES);
        auto run = nq - j >= Q ? scan<Q> : nq - j == 3 ? scan<3> : nq - j == 2 ? scan<2> : scan<1>;
        run(begin, end, tiles * LANES, qb + j * VIEWS * WORDS, rb,
            qc + j * VIEWS, rc, ptr, keys, results.data() + part * nq + j);
    };
    // Join all workers before returning. The private DLL can then be released
    // without leaving a static OpenMP pool running in an unloaded module.
    const int jobs = blocks * shards;
    const int workers = std::min(threads, jobs);
    auto each = [&](int n) {
        for (int s = n; s < jobs; s += workers) task(s);
    };
    std::vector<std::thread> pool;
    pool.reserve(workers - 1);
    try {
        for (int t = 1; t < workers; ++t) pool.emplace_back(each, t);
        each(0);
    } catch (...) {
        for (auto& thread : pool) thread.join();
        throw;
    }
    for (auto& thread : pool) thread.join();
    for (int i = 0; i < nq; ++i) {
        Result& r = results[i];
        for (int p = 1; p < shards; ++p) r.merge(results[p * nq + i]);
        const int offset = i * (k + MORGAN);
        r.average.write(index + offset, scores + offset, .2f);
        r.morgan.write(index + offset + k, scores + offset + k, 1.f);
        nearest[i] = r.tanimoto;
        for (const auto& g : r.groups) {
            *groups++ = g.peak * .2f;
            *groups++ = g.second * .2f;
            *groups++ = g.morgan;
        }
    }
    return 0;
} catch (...) {
    return 2;
}

// Copy entire packed rows from one validated donor tile, in selection order.
// Check all input and output ranges before even the first pointer addition.
extern "C" EXPORT int gather_graph(int n, int words, int capacity, const int32_t* input,
                                    const int32_t* start, const int64_t* offset,
                                    int32_t* out) {
    if (n < 1 || n > 16384 || words < 0 || words > 16384*2048 ||
        capacity < 0 || capacity > words || offset[0] != 0 || offset[n] != capacity)
        return 1;
    for (int i = 0; i < n; ++i) {
        if (offset[i+1] < offset[i] || offset[i+1] > capacity || start[i] < 0) return 1;
        const auto width = offset[i+1] - offset[i];
        if (width > 2048 || start[i] + width > words) return 1;
    }
    for (int i = 0; i < n; ++i) {
        const auto width = offset[i+1] - offset[i];
        if (width) std::copy_n(input + start[i], width, out + offset[i]);
    }
    return 0;
}

// Compact an immutable graph tile without a numerical conversion. Only the
// all-zero *bit pattern* is implicit. In particular, negative zero is stored.
// Each 32-value warp owns a mask and an offset into this tile's exact words.
extern "C" EXPORT int pack_graph(int n, const uint32_t *src, uint32_t *layout, uint32_t *words) {
    if (n <= 0 || n > 16384) return -1;
    int count = 0;
    for (int j = 0; j < n * 64; ++j, src += 32) {
        layout[2 * j + 1] = count;
#ifdef __AVX512F__
        const auto lo = _mm512_loadu_si512(src);
        const auto hi = _mm512_loadu_si512(src + 16);
        const auto a = _mm512_test_epi32_mask(lo, lo);
        const auto b = _mm512_test_epi32_mask(hi, hi);
        _mm512_mask_compressstoreu_epi32(words + count, a, lo);
        count += __builtin_popcount(a);
        _mm512_mask_compressstoreu_epi32(words + count, b, hi);
        count += __builtin_popcount(b);
        layout[2 * j] = uint32_t(a) | (uint32_t(b) << 16);
#else
        uint32_t mask = 0;
        for (int lane = 0; lane < 32; ++lane) {
            if (src[lane]) {
                mask |= uint32_t(1) << lane;
                words[count++] = src[lane];
            }
        }
        layout[2 * j] = mask;
#endif
    }
    return count;
}
