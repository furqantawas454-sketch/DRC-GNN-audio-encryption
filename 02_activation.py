# Activation analysis: exhaustive XOR and additive differential uniformity and exact nonlinearity
# (fast Walsh-Hadamard transform over all output masks) of the three candidate 16-bit activations.
import numpy as np, time, json
from common import *
from drcgnn import ACTS, M

x = np.arange(65536, dtype=np.int64)
NAMES = {"inv": "GF$(2^{16})$ inversion + rotation (used)", "arx": "three-round ARX", "quad": "quadratic + rotations (first prototype)"}


def du(S):
    rx, ra = np.zeros(65536, np.int64), np.zeros(65536, np.int64)
    for d in range(1, 65536):
        rx[d] = np.bincount(S ^ S[x ^ d], minlength=65536).max()
        ra[d] = np.bincount((S[(x + d) & M] - S) & M, minlength=65536).max()
    return rx, ra


def walsh_max(S, batch=256):
    """max over output masks b != 0 and input masks a of |sum_x (-1)^(b.S(x) + a.x)|, plus per-b maxima."""
    bits = ((S[None, :] >> np.arange(16)[:, None]) & 1).astype(np.int8)        # (16, 65536)
    per_b = np.zeros(65536, np.int64)
    for b0 in range(1, 65536, batch):
        bs = np.arange(b0, min(b0 + batch, 65536))
        mb = ((bs[:, None] >> np.arange(16)[None, :]) & 1).astype(np.int8)       # (nb, 16)
        par = (mb @ bits) & 1                                                    # (nb, 65536) parity of b.S(x)
        f = (1 - 2 * par).astype(np.int32)
        h = 1
        while h < 65536:                                                         # in-place fast WHT
            f = f.reshape(f.shape[0], -1, 2, h)
            a, c = f[:, :, 0, :].copy(), f[:, :, 1, :].copy()
            f[:, :, 0, :] = a + c; f[:, :, 1, :] = a - c
            f = f.reshape(f.shape[0], 65536); h *= 2
        per_b[bs] = np.abs(f).max(axis=1)
    return per_b


import sys
CACHE = os.path.join(OUT, "activation.npz")
res = {}
if os.path.exists(CACHE) and "--recompute" not in sys.argv:          # the exhaustive run takes about 20 minutes
    z = np.load(CACHE); res = {k: {a: z[f"{k}_{a}"] for a in ("rx", "ra", "wb")} for k in ["inv", "arx", "quad"]}
else:
    for k in ["inv", "arx", "quad"]:
        S = ACTS[k]; assert np.unique(S).size == 65536
        t0 = time.time(); rx, ra = du(S); wb = walsh_max(S)
        res[k] = dict(rx=rx, ra=ra, wb=wb)
        print(k, f"{time.time()-t0:.0f}s")
    np.savez_compressed(CACHE, **{f"{k}_{a}": v[a] for k, v in res.items() for a in v})
for k in ["inv", "arx", "quad"]:
    W = int(res[k]["wb"].max()); print(k, "xorDU", res[k]["rx"].max(), "addDU", res[k]["ra"].max(), "maxW", W, "NL", 2 ** 15 - W // 2)
rows = []
for k in ["inv", "arx", "quad"]:
    r = res[k]; W = int(r["wb"].max())
    rows.append([NAMES[k], f"{r['rx'].max():,}", f"$2^{{{np.log2(r['rx'].max() / 65536):.1f}}}$", f"{r['ra'].max():,}",
                 f"{2 ** 15 - W // 2:,}", f"$2^{{{np.log2(W / 2 / 65536):.1f}}}$"])
setnum(ActDU=res["inv"]["rx"].max(), ActAddDU=res["inv"]["ra"].max(), ActNL=2 ** 15 - res["inv"]["wb"].max() // 2,
       ActBias=np.log2(res["inv"]["wb"].max() / 2 / 65536), QuadDU=res["quad"]["rx"].max(), ArxDU=res["arx"]["rx"].max(),
       QuadBias=res["quad"]["wb"].max() / 2 / 65536)
write_table("t_activation", "Differential and linear properties of three 16-bit activations (exhaustive).", "tab:activation",
            ["Activation", "XOR-DU", "Max. DP", "Add-DU", "NL", "Max. bias"], rows, align="lrrrrr",
            note="XOR-DU and Add-DU: largest count in the XOR and additive difference tables over all 65,535 nonzero input differences. "
                 "Max.\\ DP $=$ XOR-DU$/2^{16}$. NL: nonlinearity over all nonzero output masks; Max.\\ bias $=|W|_{\\max}/2^{17}$.")

# figure: per-difference DU and per-mask Walsh maxima (sorted) for the three activations
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4))
cols = {"inv": C1, "arx": C3, "quad": C2}
for k in ["quad", "arx", "inv"]:
    r = res[k]; lw = 1.8 if k == "inv" else 1.1
    axs[0].semilogy(np.arange(1, 65536), np.sort(r["rx"][1:])[::-1] / 65536, color=cols[k], lw=lw, label=NAMES[k].replace(" (first prototype)", ""), zorder=5 if k == "inv" else 3)
    axs[1].semilogy(np.arange(1, 65536), np.sort(r["wb"][1:])[::-1] / 2 / 65536, color=cols[k], lw=lw, zorder=5 if k == "inv" else 3)
axs[0].set_ylim(2e-5, 0.15); axs[1].set_ylim(1.5e-3, 0.5)
axs[0].set_xscale("log"); axs[1].set_xscale("log")
axs[0].set_xlabel("rank of input difference (sorted)"); axs[0].set_ylabel("largest differential probability")
axs[1].set_xlabel("rank of output mask (sorted)"); axs[1].set_ylabel("largest linear bias")
axs[0].set_title("(a) XOR differential table, row maxima", fontsize=8.5); axs[1].set_title("(b) Walsh spectrum, maxima per output mask", fontsize=8.5)
axs[0].legend(frameon=False, fontsize=6.5)
fig.tight_layout(w_pad=1.5)
savefig(fig, "fig_activation")
