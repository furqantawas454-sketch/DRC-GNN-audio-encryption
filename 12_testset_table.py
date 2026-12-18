# Writes the test-set table (tables/t_testset.tex) from audio/testset.json.
from common import *
rows = []
for k, v in TESTSET.items():
    rows.append([k, v["desc"].replace("&", "\\&"), v["cat"], f"{v['sr']/1000:g}", v["ch"], f"{v['dur']:g}", v["src"].replace("&", "\\&")])
write_table("t_testset", "Test audio used in the experiments (all 16-bit PCM).",
            "tab:testset", ["ID", "Content", "Type", "Rate (kHz)", "Ch.", "Dur. (s)", "Source, licence"], rows, align="lllrrrl", size="scriptsize")
