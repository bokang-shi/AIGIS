// Exact local score in half-bit units. Each thread computes one protein pair.
// The inner stripe keeps WIDTH previous-row and vertical-gap scores in registers.
// Only the last score and last horizontal gap cross stripe boundaries.
#ifndef WIDTH
#define WIDTH 12
#endif
extern "C" __global__ void affine(const unsigned char* __restrict__ query,
                                 const unsigned char* __restrict__ donor,
                                 const int* __restrict__ qlen,
                                 const int* __restrict__ dlen,
                                 const signed char* __restrict__ matrix,
                                 unsigned int* __restrict__ scratch,
                                 short* __restrict__ out,
                                 int qstride, int dstride, int dmax, int nd, int first,
                                 int open, int extend) {
    int d = blockIdx.x*blockDim.x + threadIdx.x;
    if (d >= nd) return;
    int i = blockIdx.y + first;
    int head = blockIdx.y*dmax*dstride + d;
    int best = 0;
    int n = qlen[i], m = dlen[d];
    for (int base = 0; base < n; base += WIDTH) {
        int h[WIDTH], g[WIDTH], code[WIDTH];
        #pragma unroll
        for (int t=0; t<WIDTH; ++t) {
            h[t] = 0;
            g[t] = -open;
            code[t] = (int)query[i*qstride+base+t] * 64;
        }
        int diag = 0;
        for (int j=0; j<m; ++j) {
            int symbol = (int)donor[j*dstride+d];
            unsigned int value = base ? scratch[head+j*dstride] : 0;
            int left = value & 65535;
            int horizontal = (int)(value >> 16) - open;
            int save = left;
            #pragma unroll
            for (int t=0; t<WIDTH; ++t) {
                int previous = h[t];
                g[t] = max(previous - open, g[t] - extend);
                horizontal = max(left - open, horizontal - extend);
                int reward = (int)matrix[code[t]+symbol];
                left = max(0, max(diag + reward, max(horizontal, g[t])));
                diag = previous;
                h[t] = left;
                best = max(best, left);
            }
            diag = save;
            if (base+WIDTH < n)
                scratch[head+j*dstride] = (unsigned int)left | ((unsigned int)(horizontal+open) << 16);
        }
    }
    out[i*nd+d] = (short)best;
}
