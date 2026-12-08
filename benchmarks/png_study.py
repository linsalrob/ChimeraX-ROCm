# SPDX-License-Identifier: MIT
"""PNG encoding study: compression level, optimize, and threaded (asynchronous) encoding.
python3 png_study.py IMAGE_DIR_512 BIG_IMAGE OUT.json   (run with ChimeraX's python for its Pillow)"""
import glob, io, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
small = [np.asarray(Image.open(f).convert('RGB')) for f in sorted(glob.glob(sys.argv[1] + '/**/*.png', recursive=True))[:100]]
big = np.asarray(Image.open(sys.argv[2]).convert('RGB'))
res = {"pillow": Image.__version__, "n_small": len(small), "big_shape": list(big.shape)}

def enc(a, **kw):
    b = io.BytesIO(); Image.fromarray(a).save(b, 'PNG', **kw); return b.getbuffer().nbytes

for name, arrs in (("small_512", small), ("big_4000", [big])):
    rows = []
    for lvl in (0, 1, 3, 6, 9):
        for opt in (False, True):
            if opt and lvl != 9: continue
            t0 = time.perf_counter(); sz = sum(enc(a, compress_level=lvl, optimize=opt) for a in arrs); t = time.perf_counter() - t0
            rows.append(dict(level=lvl, optimize=opt, ms_per_image=round(1000 * t / len(arrs), 1), mb_per_image=round(sz / len(arrs) / 1e6, 3)))
    res[name] = rows
# threading: does encoding release the GIL? encode 100 small images serially vs 4 threads
for nt in (1, 2, 4, 8):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(nt) as ex:
        list(ex.map(lambda a: enc(a, compress_level=6), small))
    res[f"threads_{nt}_small_ms_per_image"] = round(1000 * (time.perf_counter() - t0) / len(small), 2)
json.dump(res, open(sys.argv[3], 'w'), indent=1); print(json.dumps(res, indent=1))
