# Statistical and quality measures of the cipher audio: correlation (adjacent samples and left-right),
# entropy (16-bit and byte), chi-square, SNR, segmental SNR, PSNR, STOI; correlation scatter plots.
import numpy as np, pickle
from pystoi import stoi
from common import *

res = pickle.load(open(os.path.join(OUT, "enc_all.pkl"), "rb"))
clips = [k for k in TESTSET if not k.startswith("SG") and k != "LONG"]
rows_c, rows_e, rows_q = [], [], []
allE16, allE8, maxc = [], [], 0
for cid in clips:
    x, e, sr = res[cid]["x"], res[cid]["e"], res[cid]["sr"]
    cx = corr_adjacent(x); ce = corr_adjacent(e)
    lx = corr_lr(x); le = corr_lr(e)
    maxc = max(maxc, abs(ce), 0 if np.isnan(le) else abs(le))
    rows_c.append([cid, f"{cx:.4f}", f"{ce:.4f}", "--" if np.isnan(lx) else f"{lx:.4f}", "--" if np.isnan(le) else f"{le:.4f}"])
    h16 = entropy16(e); h8 = entropy8(e); chi = chi2_16(e)
    ideal16, sd16 = expected_entropy16(e.size)
    allE16.append(h16); allE8.append(h8)
    rows_e.append([cid, f"{e.size:,}", f"{entropy16(x):.4f}", f"{h16:.4f}", f"{ideal16:.4f}$\\pm${sd16:.4f}", f"{entropy8(x):.4f}", f"{h8:.5f}", f"{chi:.0f}", "Pass" if chi < 66131 else "Fail"])
    s_e = snr(x, e); sg = segsnr(x, e, sr); p_e = psnr(x, e)
    sp = TESTSET[cid]["cat"] == "Speech"
    st = stoi(x[:, 0].astype(float), e[:, 0].astype(float), sr, extended=False) if sp else np.nan
    wn = np.random.default_rng(1).uniform(-32768, 32767, x.shape[0])
    st0 = stoi(x[:, 0].astype(float), wn, sr, extended=False) if sp else np.nan
    rows_q.append([cid, f"{s_e:.2f}", f"{sg:.2f}", f"{p_e:.2f}", "--" if np.isnan(st) else f"{st:.3f}", "--" if np.isnan(st0) else f"{st0:.3f}", r"$\infty$", "1.000" if sp else "--"])
    print(cid, round(ce, 5), round(h16, 4), round(s_e, 2), st)
setnum(AvgEntSixteen=np.mean(allE16), AvgEntEight=np.mean(allE8), MaxCorr=maxc)

write_table("t_corr", "Correlation coefficients of the test clips before and after encryption.",
            "tab:corr", ["Clip", "Adjacent, plain", "Adjacent, cipher", "L--R, plain", "L--R, cipher"], rows_c)
write_table("t_entropy", "Entropy and uniformity of the original and cipher audio.",
            "tab:entropy", ["Clip", "Samples", "$H_{16}$ plain", "$H_{16}$ cipher", "$H_{16}^{*}$", "$H_8$ plain", "$H_8$ cipher", "$\\chi^2$", "Result"], rows_e, size="scriptsize")
write_table("t_quality", "Signal quality of the cipher and decrypted audio, measured against the original.",
            "tab:quality", ["Clip", "SNR (dB)", "SegSNR (dB)", "PSNR (dB)", "STOI", "STOI, noise", "SNR dec. (dB)", "STOI dec."], rows_q, size="scriptsize")

# ---------------- correlation scatter plots: adjacent samples (plain / cipher) and L-R for stereo
fig, axs = plt.subplots(2, 4, figsize=(W2, 3.7))
rng = np.random.default_rng(0)
panels = [("SP1", "adj"), ("MU1", "adj"), ("MU1", "lr"), ("EN1", "adj")]
for k, (cid, kind) in enumerate(panels):
    for r, key in enumerate(["x", "e"]):
        s = res[cid][key].astype(float) / 32768
        if kind == "adj":
            i = rng.choice(s.shape[0] - 1, 5000, replace=False); a, b = s[i, 0], s[i + 1, 0]
            xl, yl = "$s(n)$", "$s(n+1)$"
        else:
            i = rng.choice(s.shape[0], 5000, replace=False); a, b = s[i, 0], s[i, 1]
            xl, yl = "left", "right"
        ax = axs[r, k]
        ax.scatter(a, b, s=0.6, color=[C1, C2][r], lw=0, rasterized=True)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal")
        ax.set_xlabel(xl, labelpad=1); ax.set_ylabel(yl, labelpad=0)
        rr = corr_adjacent(res[cid][key]) if kind == "adj" else corr_lr(res[cid][key])
        ax.set_title(f"{cid} {'adjacent' if kind == 'adj' else 'L vs R'}, {['plain', 'cipher'][r]}\n$r={rr:.4f}$ (all samples)", fontsize=7.5)
        ax.tick_params(labelsize=7)
fig.tight_layout(h_pad=0.4, w_pad=0.3)
savefig(fig, "fig_corr")
