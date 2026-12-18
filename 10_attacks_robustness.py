# Special (chosen) signals, nonce change, chi-square over many nonces, and robustness of decryption
# to noise, impulsive errors, cropping and packet loss in both modes.
import numpy as np
from pystoi import stoi
from scipy.stats import chi2 as chi2dist
from common import *
from cipher import DRCCipher as Cipher, L as WL

# ---------------- special (chosen) plaintexts
rows = []
for cid in ["SG1", "SG2", "SG3", "SG4", "SG5", "SG6"]:
    x, sr = load(cid)
    e = Cipher.to_int16(Cipher(KEY, NONCE).encrypt(x))
    N2 = NONCE.copy(); N2[0] ^= 1
    e2 = Cipher.to_int16(Cipher(KEY, N2).encrypt(x))
    rows.append([cid, TESTSET[cid]["desc"].replace("-", "--"), f"{entropy16(e):.4f}", f"{corr_adjacent(e):.4f}", f"{corr_lr(e):.4f}",
                 "Pass" if chi2_16(e) < 66131 else "Fail", f"{100 * (words(e) != words(e2)).mean():.4f}"])
    print(rows[-1])
write_table("t_special", "Cipher statistics for the special signals SG1--SG6 (44.1 kHz, 3 s, stereo).",
            "tab:special", ["Clip", "Signal", "$H_{16}$", "Adjacent corr.", "L--R corr.", "$\\chi^2$", "NSCR, new nonce (\\%)"], rows, align="llrrrcr", size="scriptsize")

# chi-square pass rate over many nonces for every special signal
fails, tot, pv = 0, 0, []
for cid in ["SG1", "SG2", "SG3", "SG4", "SG5", "SG6"]:
    x, sr = load(cid)
    for s in range(100):
        N2 = np.random.default_rng(1000 + s).integers(0, 65536, 8)
        v = chi2_16(Cipher.to_int16(Cipher(KEY, N2).encrypt(x)))
        fails += v > 66131; tot += 1; pv.append(chi2dist.sf(v, 65535))
setnum(ChiFailRate=100 * fails / tot, ChiRuns=tot, ChiPmean=np.mean(pv))
print("chi2 failures", fails, "of", tot)


# ---------------- robustness
def damage(x, y):
    return 100 * (x != y).any(1).mean()


rng = np.random.default_rng(5)
rows = []; figdata = {}; dmg_stream = {}; dmg_file = {}
for cid in ["SP1", "MU1"]:
    x, sr = load(cid); sp = TESTSET[cid]["cat"] == "Speech"
    for mode in ["stream", "file"]:
        c = Cipher(KEY, NONCE, mode=mode); ct = c.encrypt(x); C = ct["c"]; nf = C.size // WL
        tests = []
        for snr_db in [60, 40]:
            e = C.astype(float); p = np.mean((e - 32768) ** 2)
            noisy = np.clip(np.round(e + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), e.size)), 0, 65535).astype(np.int64)
            tests.append((f"Gaussian noise, {snr_db} dB", noisy, None))
        for frac in [0.0001, 0.001]:
            d = C.copy(); i = rng.choice(C.size, max(1, int(frac * C.size)), replace=False); d[i] = rng.integers(0, 65536, i.size)
            tests.append((f"Impulsive errors, {100*frac:g}\\% of samples", d, None))
        for frac in [0.05, 0.10, 0.25]:
            d = C.copy(); n0 = int(0.4 * C.size); d[n0:n0 + int(frac * C.size)] = 32768
            tests.append((f"Cropping (block set to 0), {100*frac:g}\\%", d, None))
        for frac in [0.01, 0.05, 0.10]:
            d = C.copy(); lost = rng.choice(nf, max(1, int(round(frac * nf))), replace=False)
            for f in lost:
                d[f * WL:(f + 1) * WL] = 32768
            tests.append((f"Packet loss, {100*frac:g}\\% of windows", d, lost))
        for lab, d, lost in tests:
            ct2 = dict(ct); ct2["c"] = d
            y = c.decrypt(ct2)
            if lost is not None and mode == "stream":       # the receiver knows which packets were lost: mute them
                ym = y.reshape(-1).copy()
                for f in lost:
                    ym[f * WL:(f + 1) * WL] = 0
                y = ym.reshape(y.shape)
            st = stoi(x[:, 0].astype(float), y[:, 0].astype(float), sr) if sp else np.nan
            dmg_cipher = 100 * (d != C).mean()
            key = (cid, lab)
            if mode == "stream":
                dmg_stream[key] = damage(x, y)
                rows.append([cid, lab, f"{dmg_cipher:.2f}", f"{damage(x, y):.2f}", None, f"{snr(x, y):.2f}", "--" if np.isnan(st) else f"{st:.3f}"])
                figdata[key] = y
            else:
                dmg_file[key] = damage(x, y)
            print(cid, mode, lab, round(damage(x, y), 2))
for r in rows:
    r[4] = f"{dmg_file[(r[0], r[1])]:.2f}"
write_table("t_robust", "Decryption after channel damage: share of wrong decrypted samples and quality in streaming mode.",
            "tab:robust", ["Clip", "Damage", "Cipher (\\%)", "Plain, stream (\\%)", "Plain, file (\\%)", "SNR (dB)", "STOI"],
            rows, align="llrrrrr", size="scriptsize",
            note="Cipher: share of changed cipher values. Plain: share of wrong decrypted samples in streaming and file mode. SNR and STOI refer to streaming mode; lost windows are muted because the receiver knows which packets are missing. STOI is for speech only.")

fig, axs = plt.subplots(2, 4, figsize=(W2, 2.9), sharey=True)
show = ["Impulsive errors, 0.01\\% of samples", "Cropping (block set to 0), 10\\%", "Packet loss, 5\\% of windows", "Gaussian noise, 60 dB"]
for r, cid in enumerate(["SP1", "MU1"]):
    x, sr = load(cid); t = np.arange(x.shape[0]) / sr
    for k, lab in enumerate(show):
        y = figdata[(cid, lab)]
        axs[r, k].plot(t, y[:, 0] / 32768, color=C2, lw=0.25, rasterized=True)
        axs[r, k].plot(t, x[:, 0] / 32768, color=C1, lw=0.25, alpha=0.8, rasterized=True)
        if r == 0:
            axs[r, k].set_title(f"({'abcd'[k]}) " + lab.replace("\\%", "%").replace(" (block set to 0)", ""), fontsize=7.5)
        if r == 1:
            axs[r, k].set_xlabel("time (s)")
        axs[r, k].set_ylim(-1.05, 1.05)
    axs[r, 0].set_ylabel(f"{cid}\namplitude")
from matplotlib.lines import Line2D
axs[0, 0].legend([Line2D([], [], color=C2), Line2D([], [], color=C1)], ["decrypted", "original"], frameon=True, fontsize=6, loc="lower left", framealpha=0.9)
fig.tight_layout(h_pad=0.4, w_pad=0.4)
savefig(fig, "fig_robust")
