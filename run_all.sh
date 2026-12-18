#!/bin/sh
# Runs every script in order. Raw downloads must be in ../audio_raw (see README) for step 01;
# the processed test set is already included in audio/. Step 02 reuses out/activation.npz if present
# (pass --recompute for the full exhaustive run, about 20 minutes).
set -e
python 00_quick_check.py
[ -d ../audio_raw ] && python 01_prepare_audio.py || echo "skipping 01 (audio/ already prepared)"
for s in 02_activation 02a_illustrations 03_graph 04_diffusion 07_encrypt_and_plots 08_statistics 09_differential_key 10_attacks_robustness 11_speed 12_testset_table 13_numbers; do
  echo "== $s"; python $s.py
done
