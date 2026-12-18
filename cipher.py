# DRC-GNN audio cipher: key schedule, window processing, streaming and file modes.
# Audio (int16, samples x channels) -> interleaved values v = x + 32768 in [0, 65535] -> windows of L = 4096
# values (2,048 stereo samples). Each window: input mask, R layers of the DRC-GNN (2 half-layers each,
# with swapped roles), output mask. Every half-layer also gets four per-window tweak words.
import hashlib, numpy as np
from drcgnn import HalfLayer, half_forward, half_inverse, ACTS, M, D

L = 4096                  # values per window
R = 4                     # layers (8 half-layers)


def _shake(*parts, n):
    """n 16-bit words from SHAKE-256 over the given byte strings."""
    h = hashlib.shake_256(b"".join(parts)).digest(2 * n)
    return np.frombuffer(h, "<u2").astype(np.int64)


def layer_keys(key, nonce, layers=R, n=L, split="swap"):
    """Half-layer parameters from key and nonce. split='swap': the second half-layer of each layer swaps
    the roles of A and B (default); 'random': an independent split each time (ablation only)."""
    kb, nb = np.asarray(key, "<u2").tobytes(), np.asarray(nonce, "<u2").tobytes()
    hs = []; h = n // 2
    for l in range(2 * layers):
        w = _shake(b"DRC-GNN/layer", kb, nb, l.to_bytes(2, "little"), n=3 * n + h * D + 8)
        if l % 2 == 0 or split == "random":
            perm = np.argsort(w[:n], kind="stable")
        else:
            perm = np.concatenate([perm[h:], perm[:h]])
        hs.append(HalfLayer(perm, w[n:2 * n], w[2 * n:3 * n], w[3 * n:3 * n + h * D].reshape(h, D), w[-8:]))
    return hs


def window_keys(key, nonce, j, layers=R, chain=b"", tag=b"S", n=L):
    """Per-window input mask, output mask and tweak words (2*layers x 4)."""
    w = _shake(b"DRC-GNN/window", tag, np.asarray(key, "<u2").tobytes(), np.asarray(nonce, "<u2").tobytes(),
               int(j).to_bytes(8, "little"), chain, n=2 * n + 8 * layers)
    return w[:n], w[n:2 * n], w[2 * n:].reshape(2 * layers, 4)


def enc_block(V, hs, MI, MO, TW, opts=None):
    """V: (F, n) values; MI, MO: (F, n) masks; TW: (F, 2R, 4) tweaks."""
    o = dict(opts or {}); affine = o.pop("affine", True); act = ACTS[o.pop("act", "inv")]
    x = (V + MI) & M
    for i, hl in enumerate(hs):
        x = half_forward(x, hl, TW[:, i], affine=affine, act=act, **o)
    return (x + MO) & M


def dec_block(C, hs, MI, MO, TW, opts=None):
    o = dict(opts or {}); affine = o.pop("affine", True); act = ACTS[o.pop("act", "inv")]
    x = (C - MO) & M
    for i in range(len(hs) - 1, -1, -1):
        x = half_inverse(x, hs[i], TW[:, i], affine=affine, act=act, **o)
    return (x - MI) & M


def windows(n):
    """Start indices of the windows. A partial last window is shifted back to end at n (overlap)."""
    if n <= L:
        return [0]
    st = list(range(0, n - L + 1, L))
    if st[-1] + L < n:
        st.append(n - L)
    return st


def _chain(c, prev, cur):
    """SHA-256 of the part of the previous cipher window that the current window does not overlap."""
    if prev is None:
        return b""
    seg = c[prev: min(prev + L, cur)]
    return hashlib.sha256(np.ascontiguousarray(seg, np.uint16).tobytes()).digest()


class DRCCipher:
    """key: 16 x 16-bit words (256 bits); nonce: 8 x 16-bit words (128 bits). Never reuse a nonce.
    mode='stream': independent windows (parallel, loss tolerant); mode='file': forward and backward
    chained passes, so one changed sample changes the whole file. ct_sort=True uses the bitonic network."""

    def __init__(self, key, nonce, mode="stream", layers=R, ct_sort=False, opts=None, split="swap"):
        self.key = np.asarray(key, np.uint16); self.nonce = np.asarray(nonce, np.uint16)
        self.mode = mode; self.layers = layers
        self.opts = dict(opts or {}); self.opts["ct_sort"] = ct_sort
        self.hs = {t: layer_keys(self.key, self.nonce, layers, split=split) for t in (b"S",)}[b"S"]

    def _wk(self, js, tag, chains=None):
        ks = [window_keys(self.key, self.nonce, j, self.layers, b"" if chains is None else chains[i], tag) for i, j in enumerate(js)]
        return np.array([k[0] for k in ks]), np.array([k[1] for k in ks]), np.array([k[2] for k in ks])

    def _pass(self, v, tag, chained, inverse):
        n = v.size; st = windows(n); out = v.copy()
        if not chained:
            nf = n // L
            MI, MO, TW = self._wk(range(len(st)), tag)
            f = dec_block if inverse else enc_block
            if inverse and len(st) > nf:            # undo the overlapping last window first
                s = st[-1]; out[s:s + L] = f(out[s:s + L][None], self.hs, MI[-1:], MO[-1:], TW[-1:], self.opts)[0]
            out[:nf * L] = f(out[:nf * L].reshape(nf, L), self.hs, MI[:nf], MO[:nf], TW[:nf], self.opts).reshape(-1)
            if not inverse and len(st) > nf:
                s = st[-1]; out[s:s + L] = f(out[s:s + L][None], self.hs, MI[-1:], MO[-1:], TW[-1:], self.opts)[0]
            return out
        order = range(len(st)) if not inverse else range(len(st) - 1, -1, -1)
        for j in order:
            s = st[j]; prev = st[j - 1] if j > 0 else None
            MI, MO, TW = self._wk([j], tag, [_chain(out, prev, s)])
            f = dec_block if inverse else enc_block
            out[s:s + L] = f(out[s:s + L][None], self.hs, MI, MO, TW, self.opts)[0]
        return out

    def encrypt_values(self, v):
        v = np.asarray(v, np.int64); pad = 0
        if v.size < L:
            pad = L - v.size; v = np.concatenate([v, np.zeros(pad, np.int64)])
        if self.mode == "stream":
            return self._pass(v, b"S", False, False), pad
        c = self._pass(v, b"F", True, False)
        return self._pass(c[::-1].copy(), b"B", True, False)[::-1].copy(), pad

    def decrypt_values(self, c, pad=0):
        c = np.asarray(c, np.int64)
        if self.mode == "stream":
            v = self._pass(c, b"S", False, True)
        else:
            v = self._pass(c[::-1].copy(), b"B", True, True)[::-1].copy()
            v = self._pass(v, b"F", True, True)
        return v[:v.size - pad] if pad else v

    def encrypt(self, x):
        x = np.asarray(x)
        c, pad = self.encrypt_values((x.astype(np.int64) + 32768).reshape(-1))
        return {"c": c, "pad": pad, "shape": x.shape}

    def decrypt(self, ct):
        v = self.decrypt_values(ct["c"], ct["pad"])
        return (v - 32768).astype(np.int16).reshape(ct["shape"])

    @staticmethod
    def to_int16(ct):
        return (ct["c"][: int(np.prod(ct["shape"]))] - 32768).astype(np.int16).reshape(ct["shape"])
