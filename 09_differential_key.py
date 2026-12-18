# Differential analysis (NSCR, UACI) in both modes, and key sensitivity (encryption and decryption).
import numpy as np, pickle
from scipy.signal import spectrogram
from common import *
from cipher import DRCCipher as Cipher, L as WL, windows

NS_ID = 100 * (1 - 2 ** -16)
UA_ID = 100 * 65537 / (3 * 65536)
setnum(NSCRideal=NS_ID, UACIideal=UA_ID)
clips = [k for k in TESTSET if not k.startswith("SG") and k != "LONG"]
rng = np.random.default_rng(21)
rows = []; allN, allU, allNs = [], [], []
for cid in clips:
    x, sr = load(cid)
    cf = Cipher(KEY, NONCE, mode="file"); cs = Cipher(KEY, NONCE, mode="stream")
    c1f = cf.encrypt(x)["c"]; c1s = cs.encrypt(x)["c"]
    nf, uf, nfr, ufr = [], [], [], []
    for t in range(5):
        x2 = x.copy(); i = rng.integers(x.shape[0]); ch = rng.integers(x.shape[1])
        x2[i, ch] = x2[i, ch] ^ 1 if x2[i, ch] != 32767 else 32766
        c2f = cf.encrypt(x2)["c"]; c2s = cs.encrypt(x2)["c"]
        nf.append(100 * (c1f != c2f).mean()); uf.append(100 * (np.abs(c1f - c2f) / 65535).mean())
        pos = i * x.shape[1] + ch
        st = [s for s in windows(c1s.size) if s <= pos < s + WL][-1]       # last window that holds the sample
        a = c1s[st:st + WL]; b = c2s[st:st + WL]
        nfr.append(100 * (a != b).mean()); ufr.append(100 * (np.abs(a - b) / 65535).mean())
    rows.append([cid, f"{np.mean(nf):.4f}", f"{np.mean(uf):.4f}", f"{np.mean(nfr):.4f}", f"{np.mean(ufr):.4f}"])
    allN.append(np.mean(nf)); allU.append(np.mean(uf)); allNs.append(np.mean(nfr))
    print(cid, rows[-1])
setnum(AvgNSCR=np.mean(allN), AvgUACI=np.mean(allU), AvgNSCRframe=np.mean(allNs))
write_table("t_npcr", "Plaintext sensitivity: NSCR and UACI after a one-bit change in one random sample (mean of five trials).",
            "tab:npcr", ["Clip", "NSCR file (\\%)", "UACI file (\\%)", "NSCR window (\\%)", "UACI window (\\%)"], rows)

# ---------------- key sensitivity
x, sr = load("SP1")
base = Cipher(KEY, NONCE); ct = base.encrypt(x); c0 = ct["c"]
changes = [("$K_0$, bit 0", 0, 0, "k"), ("$K_5$, bit 9", 5, 9, "k"), ("$K_{11}$, bit 15", 11, 15, "k"),
           ("$K_{15}$, bit 7", 15, 7, "k"), ("Nonce $N_3$, bit 4", 3, 4, "n")]
rows = []
for lab, w, b, kind in changes:
    K2 = KEY.copy(); N2 = NONCE.copy()
    if kind == "k":
        K2[w] ^= 1 << b
    else:
        N2[w] ^= 1 << b
    c2 = Cipher(K2, N2)
    e2 = c2.encrypt(x)["c"]
    ns = 100 * (c0 != e2).mean(); ua = 100 * (np.abs(c0 - e2) / 65535).mean()
    dec = c2.decrypt(ct)
    rows.append([lab, f"{ns:.4f}", f"{ua:.4f}", f"{snr(x, dec):.2f}", f"{np.corrcoef(x[:, 0].astype(float), dec[:, 0].astype(float))[0, 1]:.4f}"])
# all 256 key bits on the 3 s clip
xs, _ = load("SP1s"); cts = Cipher(KEY, NONCE).encrypt(xs); allks = []
for w in range(16):
    for b in range(16):
        K2 = KEY.copy(); K2[w] ^= 1 << b
        allks.append(100 * (cts["c"] != Cipher(K2, NONCE).encrypt(xs)["c"]).mean())
setnum(KeyNSCRmin=np.min(allks), KeyNSCRmean=np.mean(allks))
rows.append(["All 256 key bits (SP1s), min / mean", f"{np.min(allks):.4f} / {np.mean(allks):.4f}", "--", "--", "--"])
write_table("t_keysens", "Key sensitivity on clip SP1 when one bit of the key or nonce is flipped.",
            "tab:keysens", ["Changed bit", "NSCR (\\%)", "UACI (\\%)", "SNR wrong-key dec. (dB)", "Corr."], rows, size="scriptsize")

# ---------------- figure: wrong-key decryption
K2 = KEY.copy(); K2[0] ^= 1
dec = Cipher(K2, NONCE).decrypt(ct)
e2 = Cipher.to_int16(Cipher(K2, NONCE).encrypt(x)); e1 = Cipher.to_int16(ct)
t = np.arange(x.shape[0]) / sr
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.0))
for k, (sig, ttl, col) in enumerate([(x, "(a) decrypted, correct key", C3), (dec, "(b) decrypted, key with one bit changed", C2), (e1.astype(int) - e2.astype(int), "(c) difference of the two cipher files", C4)]):
    sig = np.asarray(sig)
    axs[0, k].plot(t, sig[:, 0] / 32768, color=col, lw=0.25, rasterized=True); axs[0, k].set_title(ttl, fontsize=8)
    axs[0, k].set_ylim(-2.05 if k == 2 else -1.05, 2.05 if k == 2 else 1.05); axs[0, k].set_xlabel("time (s)")
    f, tt, S = spectrogram(sig[:, 0].astype(float) / 32768, fs=sr, nperseg=512, noverlap=256)
    axs[1, k].pcolormesh(tt, f / 1000, 10 * np.log10(S + 1e-14), cmap="magma", vmin=-130, vmax=-30, shading="auto", rasterized=True)
    axs[1, k].set_xlabel("time (s)")
axs[0, 0].set_ylabel("amplitude"); axs[1, 0].set_ylabel("freq. (kHz)")
fig.tight_layout(h_pad=0.5, w_pad=0.5)
savefig(fig, "fig_keysens")
