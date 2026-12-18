# Diffusion inside one window: change after each half-layer for the full design and five ablations,
# the half-layers needed for full diffusion, and how predictable the difference pattern is
# (same input difference, different windows) with a static or a dynamic graph.
import numpy as np
from common import *
from cipher import layer_keys, L, R
from drcgnn import half_forward, ACTS, M

rng = np.random.default_rng(11)
P = 64                                     # random windows per test
VARIANTS = {
    "full": ("Full design", dict(), "swap"),
    "noread": ("No readout", dict(readout=False), "swap"),
    "static": ("Static graph", dict(dynamic=False), "swap"),
    "static_noread": ("Static graph, no readout", dict(dynamic=False, readout=False), "swap"),
    "randsplit": ("Independent splits", dict(), "random"),
    "additive": ("Additive update ($s=1$)", dict(affine=False), "swap"),
    "quad": ("Quadratic activation", dict(act="quad"), "swap"),
}
HL = 16                                    # follow up to 16 half-layers (8 layers)


def run(V, hs, opts, upto):
    o = dict(opts); affine = o.pop("affine", True); act = ACTS[o.pop("act", "inv")]
    tw = np.zeros((V.shape[0], 4), np.int64); out = [V]
    x = V
    for i in range(upto):
        x = half_forward(x, hs[i], tw, affine=affine, act=act, **o); out.append(x)
    return out


curves, need, worst = {}, {}, {}
for k, (lab, opts, split) in VARIANTS.items():
    hs = layer_keys(KEY, NONCE, layers=HL // 2, split=split)
    V = rng.integers(0, 65536, (P, L)); V2 = V.copy()
    pos = rng.integers(0, L, P); bit = rng.integers(0, 16, P)
    V2[np.arange(P), pos] ^= (1 << bit)
    a = run(V, hs, opts, HL); b = run(V2, hs, opts, HL)
    per = np.array([100 * (a[i] != b[i]).mean(1) for i in range(HL + 1)])        # (HL+1, P)
    curves[k] = per
    full = np.where((per >= 99.95).all(1))[0]
    need[k] = int(full[0]) if full.size else None
    worst[k] = per.min(1)
    print(lab, "half-layers to full diffusion (every trial >= 99.95%):", need[k], " mean NSCR at 2/4/8:", per[2].mean().round(3), per[4].mean().round(3), per[8].mean().round(3))
np.savez_compressed(os.path.join(OUT, "diffusion.npz"), **curves)

# predictability of the changed-node pattern and of the value difference (no readout isolates the graph)
pred = {}
for k in ["static_noread", "noread", "static", "full"]:
    lab, opts, split = VARIANTS[k]
    hs = layer_keys(KEY, NONCE, layers=2, split=split)
    V = rng.integers(0, 65536, (256, L)); V2 = V.copy(); V2[:, 7] ^= 1         # same input difference everywhere
    a = run(V, hs, opts, 4); b = run(V2, hs, opts, 4)
    res = []
    for r in (2, 3, 4):
        ch = a[r] != b[r]
        jac = []
        for i in range(0, 255, 2):
            u = ch[i] | ch[i + 1]; jac.append((ch[i] & ch[i + 1]).sum() / max(u.sum(), 1))
        node = np.argmax(ch.mean(0))                                    # most often changed node
        dv = (a[r][:, node] - b[r][:, node]) & M
        rep = np.bincount(dv, minlength=65536).max() / 256
        res.append((100 * np.mean(jac), 100 * rep, 100 * ch.mean()))
    pred[k] = res
    print(lab, res)

# table: ablation summary
rows = []
for k, (lab, _, _) in VARIANTS.items():
    c = curves[k]
    rows.append([lab, f"{c[2].mean():.2f}", f"{c[4].mean():.3f}", f"{c[8].mean():.4f}", f"{c[8].min():.2f}", "--" if need[k] is None else str(need[k])])
write_table("t_ablation", "Diffusion after a one-bit change for the full design and its ablations.", "tab:ablation",
            ["Variant", "NSCR, 2 half-l. (\\%)", "4 half-l. (\\%)", "8 half-l. (\\%)", "Min., 8 half-l. (\\%)", "Half-layers to full"], rows, align="lrrrrr",
            note=f"{P} random windows of {L:,} values, one random bit flipped in each. Full diffusion: every trial reaches NSCR $\\ge 99.95$\\%. "
                 f"``--'': not reached within {HL} half-layers. The cipher uses {2 * R} half-layers.")
rows = []
for k in ["static_noread", "noread", "static", "full"]:
    lab = VARIANTS[k][0]
    rows.append([lab] + [f"{j:.1f} / {r:.1f}" for j, r, _ in pred[k]])
write_table("t_predict", "How predictable the difference is for one fixed input difference over 256 random windows.", "tab:predict",
            ["Variant", "2 half-layers", "3 half-layers", "4 half-layers"], rows, align="lrrr",
            note="Each cell: Jaccard similarity of the sets of changed nodes for pairs of windows (\\%) / how often the most common value difference "
                 "appears at the most often changed node (\\%). 100 / 100 means a fixed, fully predictable difference; random data gives about 0 / 0.4.")
setnum(NeedFull=need["full"], NeedNoRead=need["noread"] if need["noread"] is not None else -1,
       NoReadEight=curves["noread"][8].mean(), StaticNoReadEight=curves["static_noread"][8].mean(),
       JacStatic=pred["static_noread"][0][0], JacDyn=pred["noread"][0][0], RepStatic=pred["static_noread"][0][1], RepDyn=pred["noread"][0][1])

# figure (a) mean NSCR per half-layer; (b) spread maps of one change (64 x 64 grid) after 1..4 half-layers
fig = plt.figure(figsize=(W2, 2.9))
gs = fig.add_gridspec(2, 6, width_ratios=[2.6, 0.15, 1, 1, 1, 1])
ax = fig.add_subplot(gs[:, 0])
sty = {"full": (C1, "-", "o"), "noread": (C2, "--", "s"), "static": (C3, "-.", "^"), "static_noread": (C4, ":", "v"),
       "randsplit": (C5, "-", "x"), "additive": (C6, "--", "d"), "quad": ("0.4", ":", "+")}
for k, (c, ls, mk) in sty.items():
    ax.plot(range(HL + 1), curves[k].mean(1), ls=ls, color=c, marker=mk, ms=3, lw=1, label=VARIANTS[k][0].replace("($s=1$)", "(s = 1)"))
ax.axvline(2 * R, color="k", lw=0.5, ls="--"); ax.text(2 * R + 0.25, 52, "cipher (8)", fontsize=6.5, rotation=90)
ax.set_xlabel("half-layers"); ax.set_ylabel("changed values (%)"); ax.set_ylim(-2, 102); ax.set_xlim(0, HL)
ax.legend(frameon=False, fontsize=6, loc="lower right"); ax.set_title("(a) diffusion of a one-bit change", fontsize=8.5)
hs = layer_keys(KEY, NONCE, layers=2)
V = rng.integers(0, 65536, (1, L)); V2 = V.copy(); V2[0, hs[0].B[5]] ^= 1        # change a B node of half-layer 1
for row, (k, opts) in enumerate([("full", {}), ("noread", dict(readout=False))]):
    a = run(V, hs, opts, 4); b = run(V2, hs, opts, 4)
    for i in range(4):
        axm = fig.add_subplot(gs[row, 2 + i])
        axm.imshow((a[i + 1] != b[i + 1]).reshape(64, 64), cmap="cividis", interpolation="nearest", vmin=0, vmax=1)
        axm.set_xticks([]); axm.set_yticks([])
        if row == 0:
            axm.set_title(f"{i + 1} half-l.", fontsize=7.5)
        if i == 0:
            axm.set_ylabel(["full", "no readout"][row], fontsize=7.5)
fig.text(0.70, 0.97, "(b) changed nodes (yellow) on a 64 x 64 grid", ha="center", fontsize=8.5)
fig.subplots_adjust(left=0.07, right=0.99, bottom=0.14, top=0.88, wspace=0.08, hspace=0.12)
savefig(fig, "fig_diffusion")

# flip rate per bit position at the cipher output (streaming mode, one window, 200 one-bit changes)
from cipher import DRCCipher
c = DRCCipher(KEY, NONCE); flips = np.zeros(16); cnt = 0
for t in range(200):
    v = rng.integers(0, 65536, L); v2 = v.copy(); v2[rng.integers(L)] ^= 1 << int(rng.integers(16))
    a, _ = c.encrypt_values(v); b, _ = c.encrypt_values(v2)
    d = (a ^ b).astype(np.int64)
    flips += [((d >> k) & 1).mean() for k in range(16)]; cnt += 1
flips = 100 * flips / cnt
print("bit flip rate per position", flips.round(3))
setnum(BitMin=flips.min(), BitMax=flips.max())
