# DRC-GNN: an exactly invertible integer graph neural network with a data-dependent graph for stereo audio encryption

Code, test audio and results for the paper on the **dynamic rank-graph coupling GNN (DRC-GNN)** and the
**DRC-GNN-AC** audio cipher (Furqan Ahmad). The paper title is not final yet.

The network works on windows of 4,096 sixteen-bit values (left and right samples interleaved, so both
channels live in one graph). Each layer has two half-layers with swapped roles. In a half-layer:

1. the nodes of half A get keyed scores `u = sigma(x XOR k)`, where `sigma` is inversion in GF(2^16) followed by a 3-bit rotation;
2. A is **ranked by these scores**, and every node of half B links to D = 4 nodes at keyed positions in the ranking, so the **graph depends on the data**;
3. integer attention weights (always odd) and activated neighbour values give a message, and four keyed readouts (64 bits) pool all of A;
4. half B is updated by an **affine coupling** `y = s*x + t (mod 2^16)` with an odd scale `s`.

Half A is not changed, so the receiver rebuilds the same graph, the same `s` and `t`, and computes
`x = (y - t) * s^-1 (mod 2^16)`: decryption is bit-exact for every key.

The cipher (256-bit key, public 128-bit nonce) masks each window, runs 4 layers (8 half-layers) and masks again.
SHAKE-256 derives the network parameters from key and nonce, and per-window masks and readout tweaks from the window index.
**Streaming mode** keeps windows independent (parallel, a lost packet damages only its window); **file mode** adds forward
and backward chained passes, so one changed sample changes the whole file. `ct_sort=True` replaces the data-dependent sort
by a bitonic sorting network (same output, constant time).

## Quick start

```bash
pip install -r requirements.txt
python 00_quick_check.py      # round trip in both modes, constant-time sort, avalanche, error spread, timing
./run_all.sh                  # every figure and table of the paper
```

```python
from cipher import DRCCipher
from common import KEY, NONCE          # example key (16 x 16-bit words) and nonce (8 x 16-bit words)
import soundfile as sf
x, sr = sf.read("audio/MU1.wav", dtype="int16", always_2d=True)
c = DRCCipher(KEY, NONCE, mode="stream")    # or mode="file"; ct_sort=True for constant-time ranking
ct = c.encrypt(x)                           # dict: cipher values, padding, shape
y = c.decrypt(ct)                           # bit-exact copy of x
```

Never reuse a nonce with the same key.

## Scripts (run in this order)

| Script | What it does | Paper output |
|---|---|---|
| `drcgnn.py` | the network: GF(2^16) inversion activation, dynamic rank graph, attention, readouts, affine coupling, inverse, bitonic sort | Section 4, Algorithm 1 |
| `cipher.py` | the cipher: SHAKE-256 key schedule, windows, masks and tweaks, streaming and file modes | Section 5, Algorithms 2-3 |
| `common.py` | plot style, test-set list, audio measures, table writer | - |
| `00_quick_check.py` | lossless round trip, constant-time sort, avalanche, error spread, timing | - |
| `01_prepare_audio.py` | builds `audio/` from the raw downloads, generates SG1-SG6 | Table 5 |
| `02_activation.py` | exhaustive XOR/additive differential tables and Walsh spectra of three activations | Table 1, Fig. 4 |
| `02a_illustrations.py` | GNN basics, half-layer data flow, rank-graph example, cipher overview | Figs. 1, 2, 3, 7 |
| `03_graph.py` | in-degree distribution, rewiring after bit flips, neighbourhood overlap | Table 2, Fig. 5 |
| `04_diffusion.py` | diffusion per half-layer, ablation of six variants, difference predictability, bit-position flip rates | Tables 3, 4, Fig. 6 |
| `07_encrypt_and_plots.py` | encrypts all clips, checks exact decryption, waveforms, spectrograms, histograms | Figs. 8, 9, 11 |
| `08_statistics.py` | correlation, entropy, chi-square, SNR, segSNR, PSNR, STOI, scatter plots | Tables 9, 11, 13, Fig. 12 |
| `09_differential_key.py` | NSCR/UACI in both modes, key sensitivity (all 256 key bits) | Tables 7, 15, Fig. 10 |
| `10_attacks_robustness.py` | special signals, nonce change, chi-square over 600 nonces, noise, impulsive errors, cropping, packet loss | Tables 17, 18, Fig. 13 |
| `11_speed.py` | encryption/decryption time and real-time factor, constant-time sort | Table 20, Fig. 14 |
| `12_testset_table.py` | test-set table | Table 5 |
| `13_numbers.py` | writes `numbers.tex` (every number quoted in the text) | - |

Comparison tables (6, 8, 10, 12, 14, 16, 19, 21, 22) use values printed in the cited papers and are written in the LaTeX source.

## Test audio

`audio/` holds the processed 16-bit test clips (`testset.json` lists source and licence of each): LibriSpeech and
music/nature clips from the librosa example data, the Free Spoken Digit Dataset, ESC-50, and six generated signals.
To rebuild it, download the raw files into `../audio_raw` and run `01_prepare_audio.py`.

## Output folders

`figs/` (PDF + 600 dpi PNG), `tables/` (LaTeX), `out/` (cipher and decrypted WAV files, cached activation tables), `numbers.json`.

## Licence

The code is released under the MIT licence (see `LICENSE`). The test clips keep the licences of their sources, listed in `audio/testset.json`.
