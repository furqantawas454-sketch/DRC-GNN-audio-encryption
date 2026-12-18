# Explanatory figures: GNN basics (message passing, attention, readout), the dynamic rank graph on a
# small example, one coupling half-layer, and the overall cipher.
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from common import *
from drcgnn import ACT_INV

def box(ax, x, y, w, h, txt, fc="#f2f2f2", ec="0.3", fs=7, lw=0.8):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=lw))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs)

def arrow(ax, p, q, c="0.25", lw=0.8, ls="-", rad=0.0, ms=7):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))

def node(ax, x, y, lab, fc, r=0.16, fs=7, ec="0.2"):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.8, zorder=3)); ax.text(x, y, lab, ha="center", va="center", fontsize=fs, zorder=4)

# ------------------------------------------------------------- Fig. 1: GNN basics
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
P = {1: (0.4, 1.6), 2: (1.3, 2.2), 3: (2.3, 1.7), 4: (1.0, 0.7), 5: (2.0, 0.6), 6: (2.9, 0.9)}
E = [(1, 2), (2, 3), (1, 4), (4, 5), (5, 3), (3, 6), (5, 6), (2, 4)]
for a in axs:
    a.set_xlim(0, 3.3); a.set_ylim(0, 3.1); a.set_aspect("equal"); a.axis("off")
ax = axs[0]
for u, v in E:
    ax.plot(*zip(P[u], P[v]), color="0.5", lw=0.9, zorder=1)
for k, p in P.items():
    node(ax, *p, f"$v_{k}$", C6)
    dx, dy = {1: (-0.32, 0.0), 2: (0.0, 0.3), 3: (0.32, 0.08), 4: (-0.3, -0.12), 5: (0.0, -0.3), 6: (0.3, -0.18)}[k]
    ax.text(p[0] + dx, p[1] + dy, f"$h_{k}$", ha="center", va="center", fontsize=7, color="0.25")
ax.set_title("(a) graph with node features $h_i$", fontsize=8.5)
ax = axs[1]
cen = 3; nbr = [2, 5, 6]
for u, v in E:
    ax.plot(*zip(P[u], P[v]), color="0.85", lw=0.8, zorder=1)
for k, p in P.items():
    node(ax, *p, f"$v_{k}$", C5 if k == cen else (C6 if k in nbr else "0.92"))
for j, al in zip(nbr, ["$\\alpha_{32}$", "$\\alpha_{35}$", "$\\alpha_{36}$"]):
    arrow(ax, P[j], P[cen], c=C2, lw=1.2, rad=0.15)
    off = {"$\\alpha_{32}$": (-0.05, 0.22), "$\\alpha_{35}$": (-0.38, 0.0), "$\\alpha_{36}$": (0.2, 0.12)}[al]
    mx, my = (P[j][0] + P[cen][0]) / 2, (P[j][1] + P[cen][1]) / 2
    ax.text(mx + off[0], my + off[1], al, fontsize=7, color=C2)
ax.text(1.65, 0.05, "$m_3=\\sum_j \\alpha_{3j}\\,\\phi(h_j)$,  $h_3\\leftarrow U(h_3,m_3)$", ha="center", fontsize=7)
ax.set_title("(b) message passing with attention", fontsize=8.5)
ax = axs[2]
xs = np.linspace(0.35, 2.95, 6)
for k, xk in enumerate(xs, 1):
    node(ax, xk, 0.55, f"$v_{k}$", C6)
    arrow(ax, (xk, 0.73), (1.65 + (xk - 1.65) * 0.35, 2.12), c=C3, lw=0.7, ms=6)
    ax.text(xk, 0.12, f"$h_{k}$", ha="center", fontsize=7, color="0.25")
box(ax, 1.65, 2.35, 2.2, 0.42, "readout $g=\\sum_i w_i\\,\\phi(h_i)$", fc="#e6f4ef", fs=7)
ax.text(1.65, 2.82, "one global value, fed back to every node", ha="center", fontsize=6.5, color="0.3", style="italic")
ax.set_title("(c) readout (pooling) to a global value", fontsize=8.5)
fig.tight_layout(w_pad=0.4)
savefig(fig, "fig_gnn_basics")

# ------------------------------------------------------------- Fig. 2: dynamic rank graph, small example
rng = np.random.default_rng(4)
h = 8; D2 = 2
xa = rng.integers(0, 65536, h); kx = rng.integers(0, 65536, h); off = rng.integers(0, h - 1, (h, D2))
slot = (np.arange(h)[:, None] + 1 + off) % h
def nbrs(xa):
    order = np.argsort(ACT_INV[xa ^ kx], kind="stable"); return order, order[slot]
o1, n1 = nbrs(xa); xb = xa.copy(); xb[2] ^= 1; o2, n2 = nbrs(xb)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5))
for ax, (order, nb, ttl) in zip(axs, [(o1, n1, "(a) window 1"), (o2, n2, "(b) window 2: one bit of $a_3$ changed")]):
    ax.set_xlim(-0.6, h - 0.4); ax.set_ylim(-0.9, 2.9); ax.axis("off")
    rank = np.empty(h, int); rank[order] = np.arange(h)
    for i in range(h):                                     # A nodes placed by rank
        node(ax, rank[i], 2.3, f"$a_{{{i + 1}}}$", C3 if (ttl.startswith("(b)") and i == 2) else C6, r=0.24, fs=7)
    ax.text(-0.55, 2.3, "A\n(by rank)", fontsize=6.5, ha="right", va="center")
    for i in range(h):
        node(ax, i, 0.0, f"$b_{{{i + 1}}}$", "0.92", r=0.24, fs=7)
        changed = ttl.startswith("(b)") and set(n2[i]) != set(n1[i])
        for j in nb[i]:
            ax.plot([rank[j], i], [2.06, 0.24], color=C2 if changed else "0.55", lw=1.0 if changed else 0.6, zorder=1)
    ax.text(-0.55, 0.0, "B", fontsize=6.5, ha="right", va="center")
    ax.text(h / 2 - 0.5, -0.7, "edge from rank slot $r_i+1+o_{i,d}$ of A to $b_i$" if ttl.startswith("(a)") else "orange: B nodes with new neighbours", ha="center", fontsize=6.5)
    ax.set_title(ttl, fontsize=8.5)
fig.tight_layout(w_pad=0.5)
savefig(fig, "fig_rankgraph")

# ------------------------------------------------------------- Fig. 3: one coupling half-layer
fig, ax = plt.subplots(figsize=(W2, 2.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
box(ax, 0.7, 2.3, 1.1, 0.45, "$x_A$ (half A)", fc="#dbeaf7"); box(ax, 0.7, 0.6, 1.1, 0.45, "$x_B$ (half B)", fc="#fbe3d6")
box(ax, 2.5, 2.3, 1.5, 0.5, "keyed score\n$\\sigma(x_A\\oplus k_A)$")
box(ax, 4.4, 2.3, 1.4, 0.5, "rank + keyed\noffsets: edges")
box(ax, 6.3, 2.3, 1.5, 0.5, "attention $\\alpha$,\nmessage $\\mu$")
box(ax, 4.4, 1.35, 1.9, 0.45, "4 readouts (64 bits)\n+ window tweaks", fc="#e6f4ef", fs=6.5)
box(ax, 8.4, 2.3, 1.7, 0.5, "$s=2\\sigma(\\cdot)+1$ (odd)\n$t=\\sigma(\\cdot)$")
box(ax, 8.4, 0.6, 1.7, 0.5, "$y_B= s\\,x_B+t$\n(mod $2^{16}$)", fc="#fbe3d6")
box(ax, 8.4, 3.1, 1.7, 0.4, "$y_A=x_A$ (unchanged)", fc="#dbeaf7", fs=6.5)
arrow(ax, (1.25, 2.3), (1.75, 2.3)); arrow(ax, (3.25, 2.3), (3.7, 2.3)); arrow(ax, (5.1, 2.3), (5.55, 2.3)); arrow(ax, (7.05, 2.3), (7.55, 2.3))
arrow(ax, (2.5, 2.05), (3.6, 1.58)); arrow(ax, (5.35, 1.35), (7.7, 2.05))
arrow(ax, (8.4, 2.05), (8.4, 0.85)); arrow(ax, (1.25, 0.6), (7.55, 0.6))
ax.plot([0.7, 0.7], [2.52, 3.1], color="0.25", lw=0.8); arrow(ax, (0.7, 3.1), (7.55, 3.1))
ax.text(5.0, 0.1, "inverse: rebuild $s,t$ from the unchanged $x_A$, then $x_B=(y_B-t)\\,s^{-1}$ (mod $2^{16}$)", ha="center", fontsize=7)
savefig(fig, "fig_halflayer")

# ------------------------------------------------------------- Fig. 4: cipher overview
fig, ax = plt.subplots(figsize=(W2, 2.2)); ax.set_xlim(0, 10); ax.set_ylim(0, 3); ax.axis("off")
box(ax, 0.8, 2.0, 1.4, 0.6, "stereo PCM\n(int16, L/R)", fc="#dbeaf7")
box(ax, 2.6, 2.0, 1.5, 0.72, "interleave,\n+32768, windows\nof 4,096 values", fs=6.3)
box(ax, 4.3, 2.0, 1.1, 0.6, "$+M^{in}_j$")
box(ax, 6.0, 2.0, 1.7, 0.6, "DRC-GNN\n4 layers = 8 half-layers", fc="#fff2cc")
box(ax, 7.7, 2.0, 1.1, 0.6, "$+M^{out}_j$")
box(ax, 9.2, 2.0, 1.0, 0.6, "cipher\nwindow", fc="#fbe3d6")
for a, b in [(1.5, 1.85), (3.35, 3.75), (4.85, 5.15), (6.85, 7.15), (8.25, 8.7)]:
    arrow(ax, (a, 2.0), (b, 2.0))
box(ax, 2.2, 0.55, 2.4, 0.55, "key $K$ (256 bit), nonce $N$ (128 bit)", fc="#eeeeee", fs=6.5)
box(ax, 5.0, 0.55, 2.2, 0.55, "SHAKE-256: splits, node keys,\noffsets, biases (per file)", fs=6.5)
box(ax, 7.9, 0.55, 3.2, 0.55, "SHAKE-256 with $K$, $N$, window index $j$:\nmasks, tweaks (per window)", fs=6.5)
arrow(ax, (3.4, 0.55), (3.9, 0.55)); arrow(ax, (6.1, 0.55), (6.6, 0.55))
arrow(ax, (5.6, 0.83), (5.8, 1.7), ls="--"); arrow(ax, (7.9, 0.83), (7.7, 1.7), ls="--"); arrow(ax, (7.0, 0.83), (4.4, 1.7), ls="--", rad=0.1); arrow(ax, (7.4, 0.83), (6.3, 1.7), ls="--")
ax.text(5.0, 2.75, "streaming mode: windows independent; file mode: forward and backward chained passes", ha="center", fontsize=6.5, style="italic")
savefig(fig, "fig_overview")
print("done")
