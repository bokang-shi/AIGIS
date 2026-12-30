"""Fused scan of the archived 16-ligand interleave on CUDA.

Each thread processes one real query/donor pair in the five archived views.
Float32 Dice uses the same addition order and rounding as the scalar kernel.
All scores are finite and non-negative, so 32-bit word order is score order.
A 24-bit reversed donor ID breaks ties *before* top-k over physical tiles.
For a signed target, each peak update sends the smaller of the previous peak
and the new value to a second atomic maximum. This retains repeated peaks.
"""
from __future__ import annotations

import ctypes as ct
import numpy as np
from .fast_encoder_graph import Kernel
from .fast_encoder_search import TARGETS

_SOURCE = r"""
extern "C" __global__ void scan(
    const int stride, const int start, const int size,
    const unsigned long long *qb, const unsigned long long *ref,
    const float *qc, const float *rc, const int *ptr, const short *keys,
    long long *out, unsigned *nearest, unsigned *groups) {
    const int local = blockIdx.x * blockDim.x + threadIdx.x;
    const int id = start + local;
    const int i = blockIdx.y;
    const int n = gridDim.y;
    if (local >= stride) return;
    if (id >= size) {
        out[i * stride + local] = -1;
        out[(i + n) * stride + local] = -1;
        return;
    }
    float total = 0.f, m = 0.f;
    for (int f = 0; f < 5; ++f) {
        const int lane = local & 15;
        const int addr = (stride * f + local - lane) * 32 + lane;
        const int begin = (5 * i + f) * 32;
        int hits = 0;
        #pragma unroll
        for (int w = 0; w < 32; ++w)
            hits += __popcll(qb[begin + w] & ref[addr + 16*w]);
        const float mass = qc[5*i + f] + rc[stride*f + local];
        const float dice = __fdiv_rn(2.f * hits, fmaxf(1.f, mass));
        total = __fadd_rn(total, dice);
        if (f == 0) {
            m = dice;
            const float tan = __fdiv_rn(float(hits), fmaxf(1.f, mass - hits));
            atomicMax(nearest + i, __float_as_uint(tan));
        }
    }
    const unsigned a = __float_as_uint(total);
    const unsigned b = __float_as_uint(m);
    out[i * stride + local] = ((long long)a << 24) | (size - id);
    out[(i + n) * stride + local] = ((long long)b << 24) | (size - id);
    for (int p = ptr[id]; p < ptr[id + 1]; ++p) {
        const int target = keys[p];
        unsigned *cell = groups + 3 * (i * 5274 + (target < 0 ? 2637-target-1 : target));
        const unsigned previous = atomicMax(cell, a);
        atomicMax(cell + 1, previous < a ? previous : a);
        atomicMax(cell + 2, b);
    }
}
"""


class Accelerator:
    """A process-private accelerator. Results are never retained between calls."""

    def __init__(self, torch, device, event):
        self.torch = torch
        self.device = device
        self.event = event
        self.kernel = None
        self.usable = True
        self.calls = 0

    def scan(self, ref, five, bank, k, counts):
        if not self.usable:
            return None
        torch = self.torch
        with torch.inference_mode(), torch.cuda.device(self.device):
            if self.kernel is None:
                try:
                    # The caller can be a fresh CPU thread with a CUDA
                    # stream object but no current driver context yet.
                    torch.cuda.mem_get_info(self.device)
                    self.kernel = Kernel(
                        torch, self.device, source=_SOURCE, name="scan", options=("--fmad=false",),
                    )
                except (OSError, RuntimeError) as error:
                    self.event("Using exact host scan", type(error).__name__)
                    self.usable = False
                    return None
            try:
                result = self._run(ref, five, bank, k, counts)
            except torch.cuda.OutOfMemoryError:
                self.event("Using exact host scan due to GPU headroom")
                return None
            self.calls += 1
            return result

    def _run(self, ref, five, bank, k, counts):
        torch = self.torch
        n, matrix, mass = ref
        width = ((n + 15) // 16) * 16
        q = len(five)
        ptr, signed = bank

        def tensor(array):
            if not array.flags.writeable:
                array = array.copy(order='C')
            return torch.as_tensor(np.ascontiguousarray(array), device=self.device)

        qc = tensor(counts)
        qb = tensor(five.view('i8'))
        pointers, keys = tensor(ptr), tensor(signed)
        nearest = torch.zeros(q, dtype=torch.float32, device=self.device)
        groups = torch.zeros(q, 2 * TARGETS, 3, dtype=torch.float32, device=self.device)
        top, morgans = [], []
        limit = 32768
        for left in range(0, width, limit):
            right = min(width, left + limit)
            stride = right - left
            rb = tensor(matrix[:, left // 16:right // 16].view('i8'))
            rc = tensor(mass[:, left:right])
            output = torch.empty((2 * q, stride), dtype=torch.int64, device=self.device)
            self.kernel.launch(
                ((stride + 127) // 128, q), 128,
                ct.c_int(stride), ct.c_int(left), ct.c_int(n),
                qb, rb, qc, rc, pointers, keys, output, nearest, groups,
            )
            top.append(torch.topk(output[:q], min(k, stride), sorted=False).values)
            morgans.append(torch.topk(output[q:], min(32, stride), sorted=False).values)

        best = torch.topk(torch.cat(top, dim=1), k).values
        first = torch.topk(torch.cat(morgans, dim=1), 32).values
        values = torch.cat((best, first), dim=1).cpu().numpy()
        ids = (n - (values & 0xffffff)).astype("i4")
        scores = (values >> 24).astype("i4").view("f")
        groups = groups.cpu().numpy()
        scores[:, :k] *= np.float32(.2)
        groups[:, :, :2] *= np.float32(.2)
        if ids.min() < 0 or ids.max() >= n or not np.isfinite(scores).all():
            raise RuntimeError("GPU molecular scan failed.")
        return ids, scores, nearest.cpu().numpy(), groups

    def close(self):
        if self.kernel is not None:
            self.kernel.close()
            self.kernel = None
