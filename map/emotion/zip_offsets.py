"""Byte ranges of selected members in the remote world_emBODY zip (CPU, a few small range reads).
python zip_offsets.py URL N_SUBJECTS SEED OUT_TSV     -> lines: id  start  end(inclusive)  compress_size  file_size
A range covers the member's local header + data (up to the next member's header)."""
import sys, io, zipfile, numpy as np
sys.path.insert(0, "."); from rzip import HTTPFile
url, n, seed, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
f = HTTPFile(url); z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 20))
inf = sorted(z.infolist(), key=lambda i: i.header_offset)
cd_start = min(z.start_dir, f.size) if hasattr(z, "start_dir") else f.size
ends = {inf[k].filename: (inf[k + 1].header_offset - 1 if k + 1 < len(inf) else cd_start - 1) for k in range(len(inf))}
subj = sorted(int(i.filename.split("/")[1][:-4]) for i in inf if i.filename.startswith("bodymaps/") and i.filename.endswith(".mat"))
pick = sorted(np.random.default_rng(seed).choice(subj, n, replace=False).tolist()) if n < len(subj) else subj
by = {i.filename: i for i in inf}; tot = 0
with open(out, "w") as fo:
    for s in pick:
        i = by[f"bodymaps/{s}.mat"]; fo.write(f"{s}\t{i.header_offset}\t{ends[i.filename]}\t{i.compress_size}\t{i.file_size}\t{i.compress_type}\n")
        tot += ends[i.filename] - i.header_offset + 1
print(len(pick), "members", tot / 1e9, "GB to fetch")
