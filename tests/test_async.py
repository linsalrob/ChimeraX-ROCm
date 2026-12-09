# SPDX-License-Identifier: MIT
"""Asynchronous save tests (rocm backend asyncSave true).

  chimerax --offscreen --exit --script "test_async.py STRUCTURE OUT_DIR CHIMERAX_CMD"

CHIMERAX_CMD is the shell command that starts ChimeraX (used for the shutdown and kill tests,
which run in child processes). Writes OUT_DIR/report.json; exits 1 on failure.
"""
import glob, json, os, shlex, signal, subprocess, sys, time
import numpy as np
from PIL import Image
from chimerax.core.commands import run
from chimerax.core.errors import UserError

structure, out, chimerax_cmd = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
for f in glob.glob(f"{out}/**/*", recursive=True):
    if os.path.isfile(f):
        os.remove(f)
import chimerax.rocm.cmd as rc
rows = []


def record(name, ok, note=""):
    rows.append(dict(test=name, ok=bool(ok), note=note)); print(json.dumps(rows[-1]), flush=True)


def scene(i):
    run(session, f"view v0; turn y {15 * i}")        # absolute orientation (turn is cumulative)


def same(a, b):
    return np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b)))


run(session, f"open {structure}; show atoms; style sphere; lighting soft; set bgColor white; view; view name v0")

# 1. identical output to synchronous saves; 2. bounded queue
os.makedirs(f"{out}/sync", exist_ok=True); os.makedirs(f"{out}/async", exist_ok=True)
run(session, "rocm backend on asyncSave false")
for i in range(12):
    scene(i); run(session, f"save {out}/sync/f{i:02d}.png width 300 supersample 3")
run(session, "rocm backend on asyncSave true")
maxq = 0
for i in range(12):
    scene(i); run(session, f"save {out}/async/f{i:02d}.png width 300 supersample 3")
    maxq = max(maxq, len(rc._writer._pending))
run(session, "rocm wait")
record("identical_to_sync", all(same(f"{out}/sync/f{i:02d}.png", f"{out}/async/f{i:02d}.png") for i in range(12)))
record("bounded_queue", maxq <= rc._writer._max, f"max pending {maxq}, bound {rc._writer._max}")
record("no_temp_files_left", not glob.glob(f"{out}/async/.*rocm-tmp*"))

# 3. duplicate paths: the last save wins
scene(1); run(session, f"save {out}/dup.png width 300 supersample 3")
scene(7); run(session, f"save {out}/dup.png width 300 supersample 3")
run(session, "rocm wait")
record("duplicate_path_order", same(f"{out}/dup.png", f"{out}/async/f07.png"))

# 4. encoder failure propagates, leaves neither temp nor partial file
import threading
orig_save = Image.Image.save
inject = [True]
def failing_save(self, fp, *a, **k):
    # The writer encodes into an open temporary file (mkstemp), so the target is not visible here:
    # fail the first encode on a writer thread after FAILME.png is queued.
    if inject[0] and threading.current_thread().name.startswith("rocm-png"):
        inject[0] = False
        raise OSError("injected encoder failure")
    return orig_save(self, fp, *a, **k)
Image.Image.save = failing_save
try:
    run(session, f"save {out}/FAILME.png width 300 supersample 3")
    time.sleep(1.0)
    try:
        run(session, f"save {out}/after_failure.png width 300 supersample 3")
        record("failure_propagates", False, "next save did not raise")
    except UserError as e:
        record("failure_propagates", "injected encoder failure" in str(e) and "FAILME" in str(e), str(e)[:150])
finally:
    Image.Image.save = orig_save
run(session, "rocm wait")
record("failure_no_partial_or_temp", not os.path.exists(f"{out}/FAILME.png") and not glob.glob(f"{out}/.*FAILME*"))

# 5. shutdown with pending writes: child process saves 20 images and exits immediately
cxc = f"{out}/child_exit.cxc"
with open(cxc, "w") as f:
    f.write(f"open {structure}\nshow atoms\nstyle sphere\nlighting soft\nrocm backend on asyncSave true\n")
    for i in range(20):
        f.write(f"turn y 10\nsave {out}/exit/f{i:02d}.png width 400 supersample 3\n")
    f.write("exit\n")
os.makedirs(f"{out}/exit", exist_ok=True)
subprocess.run(shlex.split(chimerax_cmd) + ["--offscreen", "--nogui", "--exit", cxc], capture_output=True, timeout=600)
files = sorted(glob.glob(f"{out}/exit/f*.png"))
ok = len(files) == 20
for f in files:
    try:
        Image.open(f).load()
    except Exception:
        ok = False
record("shutdown_flushes_all", ok, f"{len(files)}/20 valid files")

# 6. premature termination: SIGKILL a child mid-batch; every target PNG that exists must be complete
cxc = f"{out}/child_kill.cxc"
os.makedirs(f"{out}/kill", exist_ok=True)
with open(cxc, "w") as f:
    f.write(f"open {structure}\nshow atoms\nstyle sphere\nlighting soft\nrocm backend on asyncSave true\n")
    for i in range(400):
        f.write(f"turn y 1\nsave {out}/kill/f{i:03d}.png width 600 supersample 3\n")
p = subprocess.Popen(shlex.split(chimerax_cmd) + ["--offscreen", "--nogui", "--exit", cxc],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
deadline = time.time() + 300
while time.time() < deadline and len(glob.glob(f"{out}/kill/f*.png")) < 20:
    time.sleep(0.2)
os.killpg(p.pid, signal.SIGKILL); p.wait()
files = glob.glob(f"{out}/kill/f*.png"); bad = 0
for f in files:
    try:
        Image.open(f).load()
    except Exception:
        bad += 1
tmps = glob.glob(f"{out}/kill/.*rocm-tmp*")
record("kill_leaves_no_partial_targets", bad == 0 and len(files) > 0,
       f"{len(files)} target files, {bad} corrupt, {len(tmps)} leftover temp files (expected possible)")

# 7. a queued GPU image never overwrites a later OpenGL fallback written to the same path
run(session, "rocm backend on asyncSave true")
scene(3); run(session, f"save {out}/order.png width 600 supersample 3")          # GPU, queued
run(session, "label #1:10-12 onTop false")                                        # unsupported: falls back
run(session, f"save {out}/order.png width 600 supersample 3")                     # OpenGL, synchronous
run(session, "rocm wait")
run(session, "rocm backend off")
run(session, f"save {out}/order_ref.png width 600 supersample 3")                 # OpenGL reference
record("fallback_after_async_same_path", same(f"{out}/order.png", f"{out}/order_ref.png"))
run(session, "label delete")

# 8. permissions of an asynchronously written file are those of a plain save (not mkstemp's 0600)
mask = os.umask(0); os.umask(mask)
mode = os.stat(f"{out}/async/f00.png").st_mode & 0o777
record("async_file_mode", mode == 0o666 & ~mask, f"mode {oct(mode)}, umask {oct(mask)}")

# 9. turning the backend off releases the writer (threads, handlers, exit hook)
run(session, "rocm backend on asyncSave true"); scene(2)
run(session, f"save {out}/off.png width 300 supersample 3")
run(session, "rocm backend off")
alive = [t.name for t in threading.enumerate() if t.name.startswith("rocm-png")]
record("backend_off_releases_writer", rc._writer is None and not alive and os.path.exists(f"{out}/off.png"),
       f"writer {rc._writer!r}, threads {alive}")

# 10. bounded queue: with every encode held, the submission after max_pending must wait
run(session, "rocm backend on asyncSave true"); scene(4)
img = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
hold = threading.Event()
def held_save(self, fp, *a, **k):
    if threading.current_thread().name.startswith("rocm-png"):
        hold.wait(60)
    return orig_save(self, fp, *a, **k)
Image.Image.save = held_save
w = rc._writer
os.makedirs(f"{out}/bound", exist_ok=True)
done = []
def submitter():
    for i in range(w._max + 1):
        w.submit(img, f"{out}/bound/b{i}.png", "PNG", {}); done.append(i)
th = threading.Thread(target=submitter); th.start()
time.sleep(2.0)
blocked = th.is_alive() and len(done) == w._max
hold.set(); th.join(60)
Image.Image.save = orig_save
run(session, "rocm wait")
record("bounded_queue_blocks", blocked and len(done) == w._max + 1,
       f"{len(done)} submissions returned while encodes were held (bound {w._max})")

# 11. a pending write failure does not stop 'rocm backend off' half way: hooks restored, error reported
import chimerax.image_formats.save as ifs
inject[0] = True
Image.Image.save = failing_save
try:
    run(session, f"save {out}/FAILME2.png width 300 supersample 3")
    time.sleep(1.0)
finally:
    Image.Image.save = orig_save
try:
    run(session, "rocm backend off")
    record("backend_off_after_failure", False, "no error reported")
except UserError as e:
    record("backend_off_after_failure", rc._writer is None and ifs.save_image is rc._original_save_image
           and "FAILME2" in str(e), str(e)[:150])

# 12. a write failure found only at exit makes ChimeraX exit with status 1 (not silently 0)
child = f"{out}/child_fail_at_exit.py"
with open(child, "w") as f:
    f.write(f"""import threading
from PIL import Image
from chimerax.core.commands import run
orig = Image.Image.save
def fail(self, fp, *a, **k):
    if threading.current_thread().name.startswith("rocm-png"):
        raise OSError("injected exit failure")
    return orig(self, fp, *a, **k)
Image.Image.save = fail
run(session, "open {structure}; rocm backend on asyncSave true; save {out}/exitfail.png width 200 supersample 1")
""")
pr = subprocess.run(shlex.split(chimerax_cmd) + ["--offscreen", "--nogui", "--exit", "--script", child],
                    capture_output=True, text=True, timeout=600)
record("failure_at_exit_status", pr.returncode == 1 and "injected exit failure" in pr.stderr + pr.stdout
       and not os.path.exists(f"{out}/exitfail.png"), f"exit status {pr.returncode}")

run(session, "rocm backend off")
ok = all(r["ok"] for r in rows)
json.dump(dict(passed=ok, rows=rows), open(f"{out}/report.json", "w"), indent=1)
print(f"ASYNC {'PASSED' if ok else 'FAILED'}: {sum(r['ok'] for r in rows)}/{len(rows)}", flush=True)
if not ok:
    os._exit(1)
