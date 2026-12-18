# Quick check: exact round trip in both modes (and with the constant-time sort), avalanche of one
# changed sample, error spread of one flipped cipher bit, and speed.
import time, numpy as np
from cipher import DRCCipher, L
from common import KEY, NONCE, load, nscr_uaci

rng = np.random.default_rng(1)
for n in (1000, L, 3 * L + 777, 200000):
    x = rng.integers(-32768, 32768, (n, 2)).astype(np.int16)
    for mode in ("stream", "file"):
        c = DRCCipher(KEY, NONCE, mode)
        assert (c.decrypt(c.encrypt(x)) == x).all(), (n, mode)
x = rng.integers(-32768, 32768, (3 * L, 2)).astype(np.int16)
c1, c2 = DRCCipher(KEY, NONCE), DRCCipher(KEY, NONCE, ct_sort=True)
assert np.array_equal(c1.encrypt(x)["c"], c2.encrypt(x)["c"]) and (c2.decrypt(c2.encrypt(x)) == x).all()
print("round trip: exact for all lengths and both modes; constant-time sort gives the same cipher")

x, sr = load("MU1")
for mode in ("stream", "file"):
    c = DRCCipher(KEY, NONCE, mode)
    t = time.time(); ct = c.encrypt(x); te = time.time() - t
    x2 = x.copy(); x2[len(x) // 2, 0] ^= 1
    ct2 = c.encrypt(x2)
    if mode == "stream":
        diff = ct["c"] != ct2["c"]; win = np.flatnonzero(diff)
        print(f"{mode}: changed values {diff.sum()} (one window = {L}), span {win.min()}..{win.max()}")
    else:
        print(f"{mode}: NSCR/UACI whole file", nscr_uaci(ct["c"], ct2["c"]))
    bad = dict(ct); bad["c"] = ct["c"].copy(); bad["c"][len(ct["c"]) // 2] ^= 1
    err = (c.decrypt(bad) != x).sum()
    print(f"   one flipped cipher bit -> {err} wrong decrypted values; encryption {te:.2f} s for {len(x)/sr:.1f} s audio")
