# Encrypts every test clip (streaming mode, demonstration key), checks lossless decryption,
# stores cipher audio, and draws waveform, spectrogram and histogram figures.
import numpy as np, pickle, soundfile as sf
from scipy.signal import spectrogram
from common import *
from cipher import DRCCipher as Cipher, L as WL

res = {}
for cid in TESTSET:
    x, sr = load(cid)
    c = Cipher(KEY, NONCE, mode="stream")
    ct = c.encrypt(x)
    y = c.decrypt(ct)
    assert np.array_equal(x, y), cid
    e = Cipher.to_int16(ct)
    sf.write(os.path.join(OUT, f"{cid}_enc.wav"), e, sr, subtype="PCM_16")
    sf.write(os.path.join(OUT, f"{cid}_dec.wav"), y, sr, subtype="PCM_16")
    res[cid] = {"x": x, "e": e, "sr": sr}
    print(cid, "lossless OK")
pickle.dump(res, open(os.path.join(OUT, "enc_all.pkl"), "wb"))

# ---------------- waveforms: rows = clips, columns = original / encrypted / decrypted
lab = {k: f"{k}: {TESTSET[k]['desc'].split(' (')[0]}" for k in MAIN}
fig, axs = plt.subplots(len(MAIN), 3, figsize=(W2, 1.25 * len(MAIN)), sharey=True)
for r, cid in enumerate(MAIN):
    x, e, sr = res[cid]["x"], res[cid]["e"], res[cid]["sr"]
    t = np.arange(x.shape[0]) / sr
    for col, (sig, ttl, cc) in enumerate([(x, "original", C1), (e, "encrypted", C2), (x, "decrypted", C3)]):
        ax = axs[r, col]
        ax.plot(t, sig[:, 0] / 32768, color=cc, lw=0.25, rasterized=True)
        if sig.shape[1] > 1:
            ax.plot(t, sig[:, 1] / 32768, color=cc, lw=0.25, alpha=0.45, rasterized=True)
        ax.set_ylim(-1.05, 1.05); ax.set_xlim(0, t[-1])
        if r == 0:
            ax.set_title(f"({'abc'[col]}) {ttl}", fontsize=9)
        if col == 0:
            ax.set_ylabel("amplitude"); ax.text(0.01, 0.97, lab[cid], transform=ax.transAxes, fontsize=6.5, va="top")
        if r == len(MAIN) - 1:
            ax.set_xlabel("time (s)")
fig.tight_layout(h_pad=0.3, w_pad=0.6)
savefig(fig, "fig_wave")

# ---------------- spectrograms
fig, axs = plt.subplots(len(MAIN), 3, figsize=(W2, 1.3 * len(MAIN)))
for r, cid in enumerate(MAIN):
    x, e, sr = res[cid]["x"], res[cid]["e"], res[cid]["sr"]
    for col, sig in enumerate([x, e, x]):
        f, t, S = spectrogram(sig[:, 0].astype(float) / 32768, fs=sr, nperseg=512, noverlap=256)
        ax = axs[r, col]
        im = ax.pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-14), cmap="magma", vmin=-130, vmax=-30, shading="auto", rasterized=True)
        if r == 0:
            ax.set_title(f"({'abc'[col]}) {['original', 'encrypted', 'decrypted'][col]}", fontsize=9)
        if col == 0:
            ax.set_ylabel(f"{cid}\nfreq. (kHz)")
        if r == len(MAIN) - 1:
            ax.set_xlabel("time (s)")
fig.tight_layout(h_pad=0.3, w_pad=0.5)
cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.01); cb.set_label("power (dB/Hz)")
savefig(fig, "fig_spec")

# ---------------- histograms (16-bit sample values, 256 bins)
fig, axs = plt.subplots(2, len(MAIN), figsize=(W2, 2.9))
for k, cid in enumerate(MAIN):
    x, e = res[cid]["x"], res[cid]["e"]
    axs[0, k].hist(x.ravel(), bins=256, range=(-32768, 32767), color=C1, lw=0)
    axs[0, k].set_yscale("log"); axs[0, k].set_title(cid, fontsize=9)
    axs[1, k].hist(e.ravel(), bins=256, range=(-32768, 32767), color=C2, lw=0)
    exp = e.size / 256
    axs[1, k].axhline(exp, color="k", lw=0.6, ls="--"); axs[1, k].set_ylim(0, exp * 1.6)
    for a in axs[:, k]:
        a.set_xticks([-32768, 0, 32767]); a.set_xticklabels(["$-2^{15}$", "0", "$2^{15}$"])
    axs[1, k].set_xlabel("sample value")
axs[0, 0].set_ylabel("count (original)"); axs[1, 0].set_ylabel("count (encrypted)")
fig.tight_layout(h_pad=0.6, w_pad=0.6)
savefig(fig, "fig_hist")
