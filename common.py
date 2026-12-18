# Common settings: plot style, test-audio list, audio loading and the quality/statistics measures.
import numpy as np, matplotlib, os, json
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, "audio")
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figs")
TAB = os.path.join(HERE, "tables")
for d in (AUD, OUT, FIG, TAB):
    os.makedirs(d, exist_ok=True)

plt.rcParams.update({
 "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
 "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
 "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
 "axes.linewidth": 0.8, "savefig.dpi": 600, "savefig.bbox": "tight", "figure.dpi": 150})
C1, C2, C3, C4, C5, C6 = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"  # Okabe-Ito
W2 = 7.16   # double-column width (inches)
W1 = 3.5    # single-column width

# fixed demonstration key (256 bits) and nonce (128 bits)
KEY = np.array([0x3A7F, 0x91C2, 0x5E08, 0xD4B6, 0x0F3D, 0x7A21, 0xC98E, 0x4B57,
                0xE612, 0x2D9A, 0x8C43, 0x1FB0, 0x6E75, 0xA3D8, 0x59C1, 0xF02E])
NONCE = np.array([0x1D2C, 0x3B4A, 0x5968, 0x7786, 0x95A4, 0xB3C2, 0xD1E0, 0xFF0E])

# test set: id -> (file, description, category)
TESTSET = json.load(open(os.path.join(AUD, "testset.json"))) if os.path.exists(os.path.join(AUD, "testset.json")) else {}
MAIN = ["SP1", "SP3", "MU1", "EN1"]   # clips shown in the figures


def savefig(fig, name, png=True):
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=300)
    if png:
        fig.savefig(os.path.join(FIG, name + ".png"), dpi=600)
    plt.close(fig)


def load(cid):
    x, sr = sf.read(os.path.join(AUD, TESTSET[cid]["file"]), dtype="int16", always_2d=True)
    return x, sr


def words(x):
    return (np.asarray(x, np.int64) + 32768).reshape(-1)


# ------------------------------------------------------------------ measures
def entropy16(x):
    h = np.bincount(words(x), minlength=65536).astype(float)
    p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


def entropy8(x):
    """Byte entropy of the 16-bit PCM stream (what most audio papers report; ideal 8)."""
    b = np.ascontiguousarray(np.asarray(x, np.int16).reshape(-1)).astype("<i2").view(np.uint8)
    h = np.bincount(b, minlength=256).astype(float); p = h[h > 0] / h.sum()
    return float(-(p * np.log2(p)).sum())


_EXP = {}


def expected_entropy16(n, trials=20):
    """Mean 16-bit entropy of n truly random uniform samples (Monte Carlo); the realistic target value."""
    if n not in _EXP:
        g = np.random.default_rng(99); v = []
        for _ in range(trials):
            h = np.bincount(g.integers(0, 65536, n), minlength=65536).astype(float); p = h[h > 0] / n
            v.append(-(p * np.log2(p)).sum())
        _EXP[n] = (float(np.mean(v)), float(np.std(v)))
    return _EXP[n]


def chi2_16(x):
    h = np.bincount(words(x), minlength=65536).astype(float)
    e = h.sum() / 65536
    return float(((h - e) ** 2 / e).sum())


def corr_adjacent(x, ch=0, n=None):
    a = np.asarray(x[:, ch], float)
    if n is not None and a.size - 1 > n:
        i = np.random.default_rng(0).choice(a.size - 1, n, replace=False)
        return float(np.corrcoef(a[i], a[i + 1])[0, 1])
    return float(np.corrcoef(a[:-1], a[1:])[0, 1])


def corr_lr(x):
    if x.shape[1] < 2:
        return np.nan
    return float(np.corrcoef(x[:, 0].astype(float), x[:, 1].astype(float))[0, 1])


def snr(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    e = ((x - y) ** 2).sum()
    return np.inf if e == 0 else float(10 * np.log10((x ** 2).sum() / e))


def psnr(x, y):
    e = ((np.asarray(x, float) - np.asarray(y, float)) ** 2).mean()
    return np.inf if e == 0 else float(10 * np.log10(32767.0 ** 2 / e))


def segsnr(x, y, sr, frame_ms=20):
    x = np.asarray(x, float).reshape(-1); y = np.asarray(y, float).reshape(-1)
    L = int(sr * frame_ms / 1000); n = x.size // L
    xs = x[:n * L].reshape(n, L); es = ((x - y)[:n * L].reshape(n, L))
    num = (xs ** 2).sum(1); den = (es ** 2).sum(1)
    keep = (num > 0) & (den > 0)
    s = 10 * np.log10(num[keep] / den[keep])
    return float(np.clip(s, -10, 35).mean()) if keep.any() else np.inf


def nscr_uaci(c1, c2):
    a = words(c1); b = words(c2)
    return 100 * float((a != b).mean()), 100 * float((np.abs(a - b) / 65535).mean())


def fmt(v, d=4):
    if isinstance(v, str):
        return v
    if v == np.inf:
        return r"$\infty$"
    if v == -np.inf:
        return r"$-\infty$"
    return f"{v:.{d}f}"


TABLE_NOTES = {
    "t_corr": 'Adjacent: neighbouring samples of the first channel. L--R: left and right channels of stereo clips.',
    "t_entropy": '$H_{16}$: entropy of the 16-bit values. $H_{16}^{*}$: mean $\\pm$ s.d. for a random signal of the same length (20 simulations), below 16 for short clips. $H_8$: byte entropy (ideal 8). $\\chi^2$: 65,536 bins, critical value 66,131 at $\\alpha=0.05$.',
    "t_keysens": 'NSCR and UACI compare the two cipher files. SNR and correlation refer to decrypting the original cipher with the changed key.',
    "t_npcr": 'File mode: whole cipher file. Streaming mode: the window that holds the changed sample, since windows are independent by design. Ideal values: 99.9985\\% and 33.3338\\%.',
    "t_quality": "Segmental SNR is limited to $[-10,35]$ dB, so $-10$ dB is its floor; $\\infty$ means bit-exact recovery. STOI is for speech only (0--1); ``STOI, noise'' is the score of white noise of the same length, the floor of the measure.",
    "t_special": 'A random signal of this length (264,600 samples) has mean 16-bit entropy 15.8098. The last column compares two nonces that differ in one bit.',
    "t_speed": 'Best of three runs (two for the constant-time sort); plain Python 3 and NumPy, no compiled code, one process, on the CPU named in Section~\\ref{sec:perf}. RTF: encryption time divided by audio duration.',
    "t_testset": 'Sources: LibriSpeech \\cite{panayotov2015}, Free Spoken Digit Dataset \\cite{fsdd}, ESC-50 \\cite{piczak2015} and librosa examples \\cite{mcfee2015}. SG1--SG6 are generated special signals for the chosen-plaintext tests.',
}


def write_table(name, caption, label, header, rows, align=None, note=None, size="footnotesize"):
    note = note or TABLE_NOTES.get(name)   # short caption + table note (details)
    align = align or ("l" + "r" * (len(header) - 1))
    s = ["\\begin{table}[!htbp]", "\\centering", f"\\{size}",
         f"\\caption{{{caption}}}\\label{{{label}}}", f"\\begin{{tabular}}{{{align}}}", "\\toprule",
         " & ".join(header) + " \\\\", "\\midrule"]
    for r in rows:
        s.append("\\midrule" if r == "MID" else " & ".join(str(c) for c in r) + " \\\\")
    s += ["\\bottomrule", "\\end{tabular}"]
    if note:
        s.append(f"\\par\\vspace{{2pt}}\\parbox{{0.95\\linewidth}}{{\\scriptsize {note}}}")
    s.append("\\end{table}")
    open(os.path.join(TAB, name + ".tex"), "w").write("\n".join(s) + "\n")


NUMS = os.path.join(HERE, "numbers.json")


def setnum(**kw):
    d = json.load(open(NUMS)) if os.path.exists(NUMS) else {}
    d.update({k: (v if isinstance(v, str) else float(v)) for k, v in kw.items()})
    json.dump(d, open(NUMS, "w"), indent=1)


def style3d(ax, xl, yl, zl, fs=8):
    """Clean 3D axes: light panes, thin grid, upright z label."""
    ax.set_xlabel(xl, labelpad=-7, fontsize=fs); ax.set_ylabel(yl, labelpad=-7, fontsize=fs); ax.set_zlabel(zl, labelpad=-7, fontsize=fs)
    ax.tick_params(labelsize=5.5, pad=-3)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0)); a.pane.set_edgecolor("0.7"); a._axinfo["grid"]["linewidth"] = 0.3
    ax.zaxis.set_rotate_label(False); ax.zaxis.label.set_rotation(90)
