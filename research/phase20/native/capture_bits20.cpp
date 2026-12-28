// Count exact bit intersections for primary-channel historical comparisons.
// Callers bind only the verified 2,048-bit primary views.
#include "capture_ordinal20.cpp"

extern "C" int intersections(int rows, int n, int nt,
    const DoseWord* inputs, const DoseWord* bank, std::uint16_t* output) {
    if(rows<1 || n<1 || nt<1 || !inputs || !bank || !output) return 1;
    // Keep a tile of donor words hot across all incoming molecules.
    constexpr int block = 448;
#pragma omp parallel for schedule(dynamic) num_threads(nt)
    for (int first=0; first<n; first+=block) {
        const int end=std::min(first+block,n);
        for (int i=0; i<rows; ++i) {
            const auto q=inputs+32LL*i;
            const auto z=output+static_cast<std::int64_t>(n)*i;
            for (int j=first;j<end;++j)
                z[j]=static_cast<std::uint16_t>(overlap(q,bank+32LL*j));
        }
    }
    return 0;
}
