"""Exact mean Dice similarity for five packed 2048-bit ligand fingerprints."""

import numpy as np


def retrieve(query, library, *, device="cuda", width=384, block=45056):
    """Return the top historical ligand neighbours after exact fingerprint exclusion."""
    import torch

    if not 0 < width <= len(library) or block < width:
        raise ValueError("Incompatible search size")

    def bits(rows):
        if rows.dtype != np.uint8 or rows.shape[1:] != (5, 256):
            raise ValueError("Expected five packed 2048-bit fingerprints")
        x = torch.tensor(rows, device=device, dtype=torch.uint8)
        digits = (1 << torch.arange(8, device=device)).byte()
        x = ((x[..., None] & digits) > 0).reshape(len(x), 5, -1)
        dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        return x.transpose(0, 1).contiguous().to(dtype), x.sum(-1).T.float()

    q, cc = bits(query)
    peaks = torch.full((len(query), width), -1.0, device=device)
    cols = torch.full((len(query), width), -1, dtype=torch.int32, device=device)
    for i in range(0, len(library), block):
        ref, rc = bits(library[i : i + block])
        for j in range(0, len(query), 384):
            sl = slice(j, j + 384)
            z = torch.zeros((len(cc[0, sl]), rc.shape[1]), device=device)
            for p in range(5):
                dot = q[p, sl] @ ref[p].T
                z.addcdiv_(
                    dot.float(),
                    (cc[p, sl, None] + rc[p][None, :]).clamp_min_(1.0),
                    value=0.4,
                )
            z.masked_fill_(z > 0.999999, -1.0)
            v, ix = torch.topk(z, min(width, z.shape[1]), 1, sorted=False)
            c = torch.cat((cols[sl], ix.int() + i), 1)
            best, take = torch.topk(torch.cat((peaks[sl], v), 1), width, 1)
            peaks[sl] = best
            cols[sl] = c.gather(1, take)
        del ref, rc
    if (peaks < 0).any():
        raise ValueError("Insufficient eligible reference ligands")
    return cols.cpu().numpy(), peaks.cpu().numpy()
