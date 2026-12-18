# The dynamic rank graph: in-degree distribution, rewiring after small changes of part A
# (dynamic vs static ranking), and neighbourhood overlap between unrelated windows.
import numpy as np
from common import *
from cipher import layer_keys, L
from drcgnn import ACT_INV, D

hs = layer_keys(KEY, NONCE)
hl = hs[0]; h = L // 2
rng = np.random.default_rng(3)


def neighbours(xa, dynamic=True):
    if dynamic:
        order = np.argsort(ACT_INV[xa ^ hl.kxA], axis=-1, kind="stable")
    else:
        order = np.argsort(hl.kxA, kind="stable")
    return order[hl.slot]                       # (h, D) neighbour positions in A for every B node


# in-degree of A nodes (how many B nodes read each A node) over 200 random windows
indeg = []
for _ in range(200):
    nb = neighbours(rng.integers(0, 65536, h))
    indeg.append(np.bincount(nb.ravel(), minlength=h))
indeg = np.concatenate(indeg)
from scipy.stats import poisson
setnum(InDegMean=indeg.mean(), InDegZero=100 * (indeg == 0).mean(), InDegMax=indeg.max(), PoissonZero=100 * poisson.pmf(0, D))

# rewiring: share of B nodes whose neighbour set changes after k bit flips in A
ks = [1, 2, 4, 8, 16]
rew = {k: [] for k in ks}; rew_bits = {b: [] for b in range(16)}
for t in range(300):
    xa = rng.integers(0, 65536, h); n0 = neighbours(xa)
    for k in ks:
        y = xa.copy()
        for _ in range(k):
            y[rng.integers(h)] ^= 1 << int(rng.integers(16))
        rew[k].append(100 * (neighbours(y) != n0).any(1).mean())
    for b in range(16):
        y = xa.copy(); y[rng.integers(h)] ^= 1 << b
        rew_bits[b].append(100 * (neighbours(y) != n0).any(1).mean())
setnum(RewireOne=np.mean(rew[1]), RewireOneMin=np.min(rew[1]), RewireFour=np.mean(rew[4]), RewireSixteen=np.mean(rew[16]))
# overlap of neighbourhoods between two unrelated windows
ov = []
for t in range(200):
    a = neighbours(rng.integers(0, 65536, h)); b = neighbours(rng.integers(0, 65536, h))
    ov.append(100 * np.mean([len(set(a[i]) & set(b[i])) / D for i in range(0, h, 8)]))
setnum(Overlap=np.mean(ov), OverlapRandom=100 * D / h)

rows = [["Dynamic (data-dependent)", f"{np.mean(rew[1]):.2f}", f"{np.min(rew[1]):.2f}", f"{np.mean(rew[4]):.2f}", f"{np.mean(rew[16]):.2f}", f"{np.mean(ov):.3f}"],
        ["Static (key only)", "0.00", "0.00", "0.00", "0.00", "100.000"]]
write_table("t_rewire", "Rewiring of the graph when part A changes.", "tab:rewire",
            ["Ranking", "1 bit (\\%)", "1 bit, min (\\%)", "4 bits (\\%)", "16 bits (\\%)", "Overlap (\\%)"], rows, align="lrrrrr",
            note=f"Share of the {h:,} B nodes whose neighbour set changes after 1, 4 or 16 random bit flips in A (300 random windows each). "
                 f"Overlap: mean share of common neighbours of a B node for two unrelated windows (random choice gives {100 * D / h:.3f}\\%).")

fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
k = np.arange(0, indeg.max() + 1)
axs[0].bar(k, np.bincount(indeg) / indeg.size, color=C1, width=0.8, label="measured")
axs[0].plot(k, poisson.pmf(k, D), "o-", color=C2, ms=3, lw=0.8, label=f"Poisson({D})")
axs[0].set_xlabel("in-degree of an A node"); axs[0].set_ylabel("share of nodes"); axs[0].legend(frameon=False, fontsize=7)
axs[0].set_title("(a) in-degree distribution", fontsize=8.5)
axs[1].boxplot([rew[k] for k in ks], tick_labels=[str(k) for k in ks], widths=0.5, flierprops=dict(ms=2), medianprops=dict(color=C2))
axs[1].set_xlabel("bits flipped in A"); axs[1].set_ylabel("B nodes rewired (%)"); axs[1].set_title("(b) rewiring vs size of change", fontsize=8.5)
axs[2].bar(range(16), [np.mean(rew_bits[b]) for b in range(16)], color=C3, width=0.8)
axs[2].set_xlabel("position of flipped bit"); axs[2].set_ylabel("B nodes rewired (%)"); axs[2].set_title("(c) rewiring vs bit position", fontsize=8.5)
axs[2].set_ylim(0, 100)
fig.tight_layout(w_pad=1.2)
savefig(fig, "fig_graph")
print({k: np.mean(v) for k, v in rew.items()}, np.mean(ov), indeg.mean(), (indeg == 0).mean())
