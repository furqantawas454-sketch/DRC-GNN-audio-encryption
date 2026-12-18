# DRC-GNN: dynamic rank-graph coupling graph neural network on 16-bit integers.
# One half-layer updates half of the nodes (part B) from the other half (part A):
#   1. A is ranked by a keyed activation of its own values; every B node links to D nodes
#      at keyed offsets in that ranking, so the graph depends on the data;
#   2. integer attention weights (odd) scale the activated neighbour values -> message;
#   3. four keyed sum-pool readouts of A (64 bits) give a global term;
#   4. affine coupling x_B <- s * x_B + t (mod 2^16), with odd scale s and shift t from the message.
# A is not changed, so the inverse half-layer rebuilds the same graph and undoes step 4 exactly.
import numpy as np

M = 0xFFFF
D = 4                     # neighbours per B node
NREAD = 4                 # readouts (4 x 16 = 64 bits)

# ------------------------------------------------------------------ GF(2^16) inversion activation
POLY = 0x1100B            # x^16 + x^12 + x^3 + x + 1 (primitive)


def _gf_tables():
    exp = np.zeros(65535, np.int64); log = np.zeros(65536, np.int64); v = 1
    for i in range(65535):
        exp[i] = v; log[v] = i; v <<= 1
        if v & 0x10000:
            v ^= POLY
    return exp, log


GF_EXP, GF_LOG = _gf_tables()
INV = np.zeros(65536, np.int64)
_nz = np.arange(1, 65536)
INV[_nz] = GF_EXP[(65535 - GF_LOG[_nz]) % 65535]


def rotl(v, r):
    return ((v << r) | (v >> (16 - r))) & M


ACT_INV = rotl(INV, 3)                                   # sigma(t) = rotl3(t^-1), t^-1 in GF(2^16), 0 -> 0
_t = np.arange(65536, dtype=np.int64)
_q = lambda t: (t * (2 * t + 1)) & M
ACT_QUAD = rotl(_q(rotl(_q(_t), 5)), 9)                  # first prototype activation (weak; kept for ablation)


def _arx3(t):
    for r, c in ((5, 0x3C6E), (9, 0xB7E1), (3, 0x9E37)):
        t = rotl(_q(t ^ c), r)
    return t


ACT_ARX = _arx3(_t)
ACTS = {"inv": ACT_INV, "quad": ACT_QUAD, "arx": ACT_ARX}


def odd_inverse(a):
    """Inverse of odd a modulo 2^16 (Newton iteration)."""
    x = a.copy()
    for _ in range(5):
        x = (x * (2 - a * x)) & M
    return x


# ------------------------------------------------------------------ bitonic (data-independent) argsort
def bitonic_argsort(v):
    """Argsort along axis 1 with a bitonic network: the same compare-exchange steps for every input.
    Ties are broken by index, so the result equals a stable argsort. Length must be a power of two."""
    F, n = v.shape
    key = (v.astype(np.int64) << 16) | np.arange(n)
    i = np.arange(n); k = 2
    while k <= n:
        j = k // 2
        while j > 0:
            p = i ^ j; m = p > i; a = i[m]; b = p[m]; up = (a & k) == 0
            x = key[:, a]; y = key[:, b]
            sw = np.where(up, x > y, x < y)
            key[:, a] = np.where(sw, y, x); key[:, b] = np.where(sw, x, y)
            j //= 2
        k *= 2
    return key & 0xFFFF


# ------------------------------------------------------------------ one half-layer
class HalfLayer:
    """Keyed parameters of one half-layer. perm: node order, first half = A, second half = B.
    kx: node keys for ranking, kb: biases, off: rank offsets (|B| x D), g: 8 constants."""

    def __init__(self, perm, kx, kb, off, g):
        self.perm, self.kx, self.kb, self.off, self.g = perm, kx, kb, off, g
        n = perm.size; h = n // 2
        self.A = perm[:h]; self.B = perm[h:]
        self.kxA = kx[self.A]
        self.wread = [(2 * np.roll(self.kxA, 13 * r + 1) + 1) & M for r in range(NREAD)]   # odd readout weights
        self.slot = (np.arange(h)[:, None] + 1 + (off % (h - 1))) % h       # rank slots of each B node
        self.grp = kb[self.B] & (NREAD - 1)                                  # readout pair of each B node


def message(xa, hl, tw, act=ACT_INV, dynamic=True, readout=True, ct_sort=False):
    """Shift t and odd scale s for the B nodes, computed from the A values only.
    xa: (F, n/2) values of A; tw: (F, 4) per-window tweak words."""
    F, h = xa.shape
    score = act[xa ^ hl.kxA]                                            # keyed activation of every A node
    if dynamic:
        order = bitonic_argsort(score) if ct_sort else np.argsort(score, axis=1, kind="stable")
    else:
        order = np.broadcast_to(np.argsort(hl.kxA, kind="stable"), (F, h))   # static: ranking by key only
    nb = np.take_along_axis(order, np.broadcast_to(hl.slot.reshape(1, -1), (F, hl.slot.size)), axis=1).reshape(F, h, D)
    xj = np.take_along_axis(xa, nb.reshape(F, -1), axis=1).reshape(F, h, D)
    att = (2 * act[xj ^ hl.g[0]] + 1) & M                               # odd attention weights
    msg = (att * act[(xj + hl.g[1]) & M]).sum(axis=2) & M
    m = (msg + hl.kb[hl.B]) & M
    if readout:
        R = np.stack([act[((score * w).sum(axis=1) + hl.g[2] + tw[:, r]) & M] for r, w in enumerate(hl.wread)], 1)  # (F, 4)
        pool = (R[:, hl.grp] + act[R[:, (hl.grp + 1) & (NREAD - 1)] ^ hl.g[5]]) & M
        m = (m + pool) & M
    s = (2 * act[m ^ hl.g[3]] + 1) & M                                  # odd scale
    t = act[(m + hl.g[4]) & M]
    return s, t


def half_forward(x, hl, tw, affine=True, **kw):
    s, t = message(x[:, hl.A], hl, tw, **kw)
    y = x.copy()
    y[:, hl.B] = ((s if affine else 1) * x[:, hl.B] + t) & M
    return y


def half_inverse(y, hl, tw, affine=True, **kw):
    s, t = message(y[:, hl.A], hl, tw, **kw)
    x = y.copy()
    d = (y[:, hl.B] - t) & M
    x[:, hl.B] = (d * odd_inverse(s)) & M if affine else d
    return x
