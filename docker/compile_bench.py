#!/usr/bin/env python3
"""OSRR replication: reproduce Fig. 2 (compile times of VariableMap vs VariableLazyMap).

Re-uses the exact compiler command CMake generated for docker/bench/compile_bench.cpp
(Release, -O3, Ungar's -fconstexpr-* flags) and recompiles it for each (N, NUM_ROTORS, lazy)
with -DBENCH_N/-DBENCH_NR/-DBENCH_LAZY, measuring wall time of a single g++ process
(object file only, no linking). Usage: compile_bench.py <build_dir> [N list] [NR list]
"""
import json, os, shlex, subprocess, sys, time

build = sys.argv[1]
ns = [int(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "30,150,390").split(",")]
nrs = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "4,8").split(",")]
cmds = json.load(open(os.path.join(build, "compile_commands.json")))
entry = next(e for e in cmds if e["file"].endswith("compile_bench.cpp"))
args = shlex.split(entry["command"]) if "command" in entry else entry["arguments"]
# drop '-o <obj>'
clean, skip = [], False
for a in args:
    if skip:
        skip = False
        continue
    if a == "-o":
        skip = True
        continue
    clean.append(a)
print("[bench] base command:", " ".join(clean))
rows, ok = [], True
for nr in nrs:
    for n in ns:
        res = {}
        for lazy in (0, 1):
            cmd = clean + [f"-DBENCH_N={n}", f"-DBENCH_NR={nr}", f"-DBENCH_LAZY={lazy}", "-o", "/tmp/bench.o"]
            t0 = time.monotonic()
            p = subprocess.run(cmd, cwd=entry["directory"], capture_output=True, text=True)
            dt = time.monotonic() - t0
            if p.returncode != 0:
                ok = False
                print(f"[bench] N={n} NR={nr} lazy={lazy} FAILED rc={p.returncode}\n{p.stderr[-2000:]}")
                res[lazy] = float("nan")
            else:
                res[lazy] = dt
            print(f"[bench] N={n:4d} NUM_ROTORS={nr} {'VariableLazyMap' if lazy else 'VariableMap    '}: {dt:6.1f} s", flush=True)
        rows.append((n, nr, res[0], res[1]))
print("[bench] summary (compile time [s], single g++ process, -O3):")
print("[bench]    N  NUM_ROTORS  VariableMap  VariableLazyMap")
for n, nr, a, b in rows:
    print(f"[bench] {n:4d}  {nr:10d}  {a:11.1f}  {b:15.1f}")
sys.exit(0 if ok else 1)
