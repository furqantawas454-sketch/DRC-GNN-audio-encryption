# Builds the test set in audio/: open-licence speech, music and environmental clips plus generated
# special signals, all stored as 16-bit PCM WAV. Raw downloads are expected in ../audio_raw
# (see README for the source URLs: LibriSpeech clips and music from the librosa example data,
# Free Spoken Digit Dataset, ESC-50).
import numpy as np, soundfile as sf, os, json, glob, sys
from math import gcd
from scipy.signal import resample_poly, chirp, square

RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "audio_raw")
AUD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio")
os.makedirs(AUD, exist_ok=True)


def rd(name):
    x, sr = sf.read(os.path.join(RAW, name), always_2d=True)
    return x, sr


def wr(cid, x, sr, desc, cat, src):
    x = np.clip(np.round(np.asarray(x) * 32767), -32768, 32767).astype(np.int16) if x.dtype != np.int16 else x
    fn = f"{cid}.wav"
    sf.write(os.path.join(AUD, fn), x, sr, subtype="PCM_16")
    T[cid] = {"file": fn, "desc": desc, "cat": cat, "sr": sr, "ch": int(x.shape[1]),
              "dur": round(x.shape[0] / sr, 2), "src": src}


def cut(x, sr, t0, dur):
    return x[int(t0 * sr):int((t0 + dur) * sr)]


T = {}
x, sr = rd("lib_5703-47212-0000.hq.ogg")
wr("SP1", cut(x, sr, 0.5, 10), sr, "Male read speech (LibriSpeech 5703-47212-0000)", "Speech", "LibriSpeech, CC BY 4.0")
wr("SP1s", cut(x, sr, 0.5, 3), sr, "SP1, first 3 s", "Speech", "LibriSpeech, CC BY 4.0")
x, sr = rd("lib_198-209-0000.hq.ogg")
wr("SP2", cut(x, sr, 0.3, 10), sr, "Female read speech (LibriSpeech 198-209-0000)", "Speech", "LibriSpeech, CC BY 4.0")
d = [rd(f"fsdd_{k}_jackson_1.wav")[0] for k in [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]]
gap = np.zeros((400, 1))
x = np.concatenate(sum([[a, gap] for a in d], []))
wr("SP3", x, 8000, "Spoken digit string 3141592653 (FSDD, 8 kHz)", "Speech", "FSDD, CC BY-SA 4.0")
for cid, f, t0, desc, src in [
        ("MU1", "lib_Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).hq.ogg", 5, "Brahms, Hungarian Dance No. 5 (string orchestra)", "Musopen, public domain"),
        ("MU2", "lib_Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.hq.ogg", 20, "Tchaikovsky, Dance of the Sugar Plum Fairy", "K. MacLeod, CC BY 3.0"),
        ("MU3", "lib_admiralbob77_-_Choice_-_Drum-bass.hq.ogg", 2, "Choice, drum and bass stems", "Admiral Bob, CC BY-NC")]:
    x, sr = rd(f)
    wr(cid, cut(x, sr, t0, 10), sr, desc, "Music (stereo)", src)
for cid, f, desc in [("EN1", "esc_1-100032-A-0.wav", "Dog bark"), ("EN2", "esc_1-17367-A-10.wav", "Rain"),
                     ("EN3", "esc_1-31482-A-42.wav", "Siren")]:
    x, sr = rd(f)
    wr(cid, x, sr, desc + " (ESC-50)", "Environment", "ESC-50, CC BY-NC")
x, sr = rd("lib_456440__inspectorj__bird-whistling-robin-single-13.hq.ogg")
wr("EN4", x, sr, "Robin song, stereo", "Environment", "InspectorJ, CC BY")
x, sr = rd("lib_glacier-bay-humpback.hq.ogg")
wr("EN5", cut(x, sr, 0, 10), sr, "Humpback whale song", "Environment", "US NPS, public domain")
x, sr = rd("lib_Kevin_MacLeod_-_Vibe_Ace.hq.ogg")
wr("LONG", cut(x, sr, 0, 60), sr, "Vibe Ace, 60 s stereo (speed test)", "Music (stereo)", "K. MacLeod, CC BY 3.0")

# generated special signals (44.1 kHz, 3 s, stereo)
sr = 44100; n = 3 * sr; t = np.arange(n) / sr
st = lambda a, b=None: np.stack([a, a if b is None else b], 1)
wr("SG1", np.zeros((n, 2), np.int16), sr, "Silence (all zeros)", "Special", "generated")
wr("SG2", st(0.5 * np.sin(2 * np.pi * 1000 * t)), sr, "1 kHz sine, L = R", "Special", "generated")
wr("SG3", st(0.5 * chirp(t, 50, 3, 15000), 0.5 * chirp(t, 15000, 3, 50)), sr, "Linear chirp 50 Hz-15 kHz (R reversed)", "Special", "generated")
wr("SG4", st(0.4 * square(2 * np.pi * 440 * t)), sr, "440 Hz square wave", "Special", "generated")
imp = np.zeros((n, 2), np.int16); imp[n // 2] = 32767
wr("SG5", imp, sr, "Single impulse", "Special", "generated")
wr("SG6", st(np.clip(np.random.default_rng(5).normal(0, 0.2, n), -1, 1)), sr, "White noise, identical channels", "Special", "generated")
json.dump(T, open(os.path.join(AUD, "testset.json"), "w"), indent=1)
for k, v in T.items():
    print(k, v["sr"], v["ch"], v["dur"], v["desc"])
