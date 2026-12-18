# Writes numbers.tex: LaTeX macros for every number quoted in the text, from numbers.json.
import json, os
from common import HERE
d = json.load(open(os.path.join(HERE, "numbers.json")))
if "EncTenCT" in d and "EncTen" in d:
    d["CTslow"] = d["EncTenCT"] / d["EncTen"]
f = {"SepIter": "{:.0f}", "EqMinMod": "{:.2f}", "EqMaxMod": "{:.2f}", "EqR": "{:.2f}",
     "LEx": "{:.4f}", "LEy": "{:.4f}", "LEz": "{:.4f}", "LEw": "{:.4f}", "LEsum": "{:.4f}",
     "OnsetA": "{:.2f}", "OnsetB": "{:.2f}", "OnsetC": "{:.2f}", "OnsetK": "{:.2f}", "PlaneShareMin": "{:.2f}", "PlaneShareMax": "{:.2f}",
     "DomainN": "{:,.0f}", "DomainShare": "{:.1f}", "DomainMinLz": "{:.2f}", "InitSpreadW": "{:.3f}", "InitSpreadX": "{:.3f}",
     "KzeroX": "{:.4f}", "KzeroZ": "{:.4f}", "SampEnOurs": "{:.4f}", "KOurs": "{:.4f}",
     "BfNSCR": "{:.4f}", "BfNSCRmin": "{:.4f}", "BfBits": "{:.2f}", "BfTime": "{:.0f}", "ChTime": "{:.0f}", "BfErr": "{:,.0f}", "ChErr": "{:.0f}",
     "ChNSCRmin": "{:.4f}", "DiffRepBf": "{:.1f}", "DiffRepCh": "{:.0f}",
     "AvgEntSixteen": "{:.4f}", "AvgEntEight": "{:.4f}", "MaxCorr": "{:.4f}", "NSCRideal": "{:.4f}", "UACIideal": "{:.4f}",
     "AvgNSCR": "{:.4f}", "AvgUACI": "{:.4f}", "AvgNSCRframe": "{:.4f}", "KeyNSCRmin": "{:.4f}", "KeyNSCRmean": "{:.4f}",
     "EncSixty": "{:.2f}", "DecSixty": "{:.2f}", "RTF": "{:.4f}", "Thr": "{:.0f}", "EncTen": "{:.3f}", "RTFTen": "{:.4f}", "EncTenSixteen": "{:.3f}", "RTFSixteen": "{:.4f}", "DomainBad": "{:.0f}", "ChiFailRate": "{:.1f}", "ChiRuns": "{:.0f}", "ChiPmean": "{:.2f}",
     "CTslow": "{:.1f}", "EncTenCT": "{:.2f}", "RTFTenCT": "{:.3f}", "ActDU": "{:.0f}", "ActAddDU": "{:.0f}", "ActNL": "{:,.0f}", "ActBias": "{:.1f}",
     "QuadDU": "{:,.0f}", "ArxDU": "{:.0f}", "QuadBias": "{:.3f}", "InDegMean": "{:.1f}", "InDegZero": "{:.2f}", "InDegMax": "{:.0f}", "PoissonZero": "{:.2f}",
     "RewireOne": "{:.1f}", "RewireOneMin": "{:.1f}", "RewireFour": "{:.1f}", "RewireSixteen": "{:.1f}", "Overlap": "{:.3f}", "OverlapRandom": "{:.3f}",
     "NeedFull": "{:.0f}", "NeedNoRead": "{:.0f}", "NoReadEight": "{:.3f}", "StaticNoReadEight": "{:.2f}", "JacStatic": "{:.1f}", "JacDyn": "{:.1f}",
     "RepStatic": "{:.1f}", "RepDyn": "{:.1f}", "BitMin": "{:.2f}", "BitMax": "{:.2f}"}
for k in list(d):
    if k.startswith("PhaseLE"):
        f[k] = "{:.3f}"
out = []
for k, v in d.items():
    s = f.get(k, "{}").format(v) if not isinstance(v, str) else v
    out.append(f"\\newcommand{{\\{k}}}{{{s.replace(',', '{,}')}}}")
open(os.path.join(HERE, "numbers.tex"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
