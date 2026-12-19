"""Lossless BF16 K/V cache. One program handles a contiguous 512-channel tile.

Common values keep sign, seven fraction bits and a four-bit local exponent.
Code zero represents +0; small positive codes index the original BF16 bits
in a side table. A tile that needs more slots triggers a wider table retry.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(x, extra, overflow, tile, slots):
    raw = x.to(tl.uint16, bitcast=True).to(tl.int32)
    exp = (raw >> 7) & 255
    # The top exponent always fits. Exceptionally wide tiles may reserve
    # more than one exponent bin for escape codes, up to 511 exceptions.
    limit = tl.maximum(slots, 128)
    bias = tl.maximum((tl.max(exp, 0) - 15) * 128, -limit)
    mag = (raw & 32767) - bias
    escape = (mag < limit) & (raw != 0)
    rank = tl.cumsum(escape.to(tl.int32), 0)
    tl.store(extra + tile * slots, bias)
    tl.store(extra + tile * slots + rank, raw, escape & (rank < slots))
    tl.atomic_or(overflow, 1, mask=tl.max(rank, 0) >= slots, sem="relaxed")
    ordinary = ((raw & 32768) >> 4) | mag
    return tl.where(raw == 0, 0, tl.where(escape, tl.minimum(rank, slots - 1), ordinary))


@triton.jit
def _pack(K, V, INDEX, PERM, LO, HI, EK, EV, FLAG, S, T, U, SLOTS,
          TILES: tl.constexpr, GATHER: tl.constexpr, SCATTER: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // TILES
    batch = row // S
    pos = row % S
    src = batch * T + (tl.load(PERM + pos) if GATHER else pos)
    dst = batch * U + (tl.load(INDEX + pos) if SCATTER else pos)
    tile = dst * TILES + pid % TILES
    c = tl.arange(0, 512)
    i = (src * TILES + pid % TILES) * 512 + c
    k = tl.load(K + i)
    v = tl.load(V + i)
    a = _encode(k, EK, FLAG, tile, SLOTS)
    b = _encode(v, EV, FLAG, tile, SLOTS)
    j = tile * 512 + c
    tl.store(LO + j, a | ((b & 15) << 12))
    tl.store(HI + j, b >> 4)


@triton.jit
def _decode(code, extra, tile, slots):
    bias = tl.load(extra + tile * slots).to(tl.int32)
    special = code < tl.maximum(slots, 128)
    saved = tl.load(extra + tile * slots + code, special & (code != 0), 0)
    raw = ((code & 2047) + bias) | ((code & 2048) << 4)
    return tl.where(special, saved.to(tl.int32), raw).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _pair(LO, HI, EK, EV, tile, slots):
    i = tile * 512 + tl.arange(0, 512)
    lo = tl.load(LO + i).to(tl.int32) & 65535
    hi = tl.load(HI + i).to(tl.int32)
    k = _decode(lo & 4095, EK, tile, slots)
    v = _decode((lo >> 12) | (hi << 4), EV, tile, slots)
    return k, v


@triton.jit
def _unpack(LO, HI, EK, EV, SLOTS, K, V):
    tile = tl.program_id(0)
    k, v = _pair(LO, HI, EK, EV, tile, SLOTS)
    i = tile * 512 + tl.arange(0, 512)
    tl.store(K + i, k)
    tl.store(V + i, v)


class PackedKV:
    def __init__(self, shape, device, slots=8, zero=False):
        self.shape = tuple(shape)
        assert slots in (8, 16, 32, 64, 128, 256, 512)
        b, n, h, c = shape
        assert (h * c) % 512 == 0
        self.tiles = h * c // 512
        size = b * n * self.tiles
        self.lo = torch.empty(size * 512, device=device, dtype=torch.int16)
        self.hi = torch.empty(size * 512, device=device, dtype=torch.uint8)
        self.slots = slots
        self.ek = torch.empty(size * slots, device=device, dtype=torch.int16)
        self.ev = torch.empty_like(self.ek)
        self.overflow = torch.empty((), device=device, dtype=torch.int32)
        if zero:
            self.lo.zero_()
            self.hi.zero_()
            self.ek.zero_()
            self.ev.zero_()

    def args(self):
        return self.lo, self.hi, self.ek, self.ev, self.slots

    def unpack(self):
        k = torch.empty(self.shape, device=self.lo.device, dtype=torch.bfloat16)
        v = torch.empty_like(k)
        _unpack[(self.lo.numel() // 512,)](*self.args(), k, v, num_warps=4)
        return k, v

    def write(self, k, v, *, gather=None, scatter=None):
        """Only write entire tokens. Scatter destinations must be unique."""
        assert k.dtype == v.dtype == torch.bfloat16 and k.shape == v.shape
        assert k.is_contiguous() and v.is_contiguous()
        assert k.shape[0] == self.shape[0] and k.shape[2:] == self.shape[2:]
        n = len(gather) if gather is not None else k.shape[1]
        assert n == (len(scatter) if scatter is not None else self.shape[1])
        if not n:
            return self
        self.overflow.zero_()
        _pack[(k.shape[0] * n * self.tiles,)](
            k, v, scatter, gather, self.lo, self.hi, self.ek, self.ev,
            self.overflow, n, k.shape[1], self.shape[1], self.slots, self.tiles,
            gather is not None, scatter is not None, num_warps=4,
        )
        if not self.overflow.item():
            return self
        # Failed writes only touch rows still available in k/v. Restore these
        # from the source, preserving all untouched rows exactly.
        if scatter is not None:
            old_k, old_v = self.unpack()
            old_k.index_copy_(1, scatter, k)
            old_v.index_copy_(1, scatter, v)
            k, v = old_k, old_v
        return PackedKV(self.shape, k.device, self.slots * 2).write(k, v, gather=gather)


@triton.jit
def _lerp(left, right, f):
    a = left.to(tl.float32)
    b = right.to(tl.float32)
    return tl.where(f < 0.5, tl.fma(f, a-b, b), tl.fma(-(1.0-f), a-b, a)).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _restore(L0, L1, L2, L3, LS, R0, R1, R2, R3, RS, D0, D1, D2, D3, DS,
             K, V, MAP, OK, OV, DK, DV, N, A, Q, F, TILES: tl.constexpr,
             LAST: tl.constexpr):
    tile = tl.program_id(0)
    row = tile // TILES
    batch = row // N
    token = row % N
    query = tl.load(MAP + token)
    c = tl.arange(0, 512)
    dst = tile * 512 + c
    src = ((batch * Q + query) * TILES + tile % TILES) * 512 + c
    if query >= 0:
        k = tl.load(K + src)
        v = tl.load(V + src)
        tl.store(OK + dst, k)
        tl.store(OV + dst, v)
        if not LAST:
            kl, vl = _pair(L0, L1, L2, L3, tile, LS)
            kr, vr = _pair(R0, R1, R2, R3, tile, RS)
            tl.store(DK + src, k.to(tl.float32) - _lerp(kl, kr, F))
            tl.store(DV + src, v.to(tl.float32) - _lerp(vl, vr, F))
    else:
        kl, vl = _pair(L0, L1, L2, L3, tile, LS)
        kr, vr = _pair(R0, R1, R2, R3, tile, RS)
        ak = _lerp(kl, kr, F)
        av = _lerp(vl, vr, F)
        if token < A:
            offset = (batch * A + token) * TILES + tile % TILES
            dk, dv = _pair(D0, D1, D2, D3, offset, DS)
            ak += dk.to(tl.float32)
            av += dv.to(tl.float32)
        tl.store(OK + dst, ak)
        tl.store(OV + dst, av)


def restore(left, right, delta, k, v, positions, query_map, out_k, out_v, fraction, last):
    assert k.is_contiguous() and v.is_contiguous()
    dk = torch.empty_like(k) if not last else k
    dv = torch.empty_like(v) if not last else v
    _restore[(left.lo.numel() // 512,)](
        *left.args(), *right.args(), *delta.args(), k, v, query_map,
        out_k, out_v, dk, dv, left.shape[1], delta.shape[1], k.shape[1],
        fraction, left.tiles, last, num_warps=4, enable_fp_fusion=False,
    )
    return delta if last else delta.write(dk, dv, scatter=positions)
