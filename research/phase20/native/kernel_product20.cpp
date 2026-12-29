#include <cstdint>
#include <limits>
#include <omp.h>

// All single products fit int32 (even 65535 * -32768). All complete and
// partial sums are exact signed integers also representable in binary64.
extern "C" int products(int m,int n,int h,const std::uint16_t* affinity,
                        const std::int16_t* coefficients,double* sums,int threads) {
    if (m<=0 || m>10000 || n<=0 || n>256 || h<=0 || h>50000 ||
        threads<=0 || threads>32 || !affinity || !coefficients || !sums)
        return 1;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int k=0;k<h;k++) {
        const std::int16_t* z=coefficients+static_cast<std::int64_t>(k)*m;
        for (int i=0;i<n;i++) {
            const std::uint16_t* a=affinity+static_cast<std::int64_t>(i)*m;
            std::int64_t total=0;
            #pragma omp simd reduction(+:total)
            for (int j=0;j<m;j++) {
                const std::int32_t p=static_cast<std::int32_t>(a[j])*static_cast<std::int32_t>(z[j]);
                total+=p;
            }
            sums[static_cast<std::int64_t>(i)*h+k]=static_cast<double>(total);
        }
    }
    return 0;
}
