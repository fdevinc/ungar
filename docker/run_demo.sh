#!/usr/bin/env bash
# OSRR replication demo for Ungar (IROS 2023). Headless, CPU-only, self-terminating.
#   1) ctest: upstream unit tests + examples (incl. quadrotor / rc_car / quadruped NMPC)
#   2) timed NMPC examples: codegen+JIT time, per-MPC-step SoftSQP time, derivative eval time
#   3) Fig. 2 compile-time benchmark: VariableMap vs VariableLazyMap (multirotor, N x NUM_ROTORS)
# Env: BENCH_N (default 30,150,390), BENCH_NR (default 4,8), SKIP_BENCH=1 to skip step 3.
set -u
B=/ungar_osrr/build
fail=0
echo "[demo] host: $(nproc) visible cores; $(uptime)"
echo "[demo] ===== 1) ctest ====="
cd "$B" && ctest --output-on-failure 2>&1 | tail -n 25 | tee /tmp/ctest.log
grep -q "100% tests passed" /tmp/ctest.log || fail=1

echo "[demo] ===== 2) timed NMPC examples (single thread) ====="
for ex in quadrotor rc_car quadruped; do
  echo "[demo] --- $ex ($(uptime | sed 's/.*load/load/'))"
  "$B/osrr.timed.$ex" > "/tmp/$ex.log" 2>&1; rc=$?
  grep -E "\[timing\]" "/tmp/$ex.log"
  grep -E "t = " "/tmp/$ex.log" | sed -n '1p;$p'
  [ $rc -eq 0 ] && grep -q "MPC step" "/tmp/$ex.log" || { echo "[demo] $ex FAILED rc=$rc"; tail -5 "/tmp/$ex.log"; fail=1; }
done

if [ "${SKIP_BENCH:-0}" != "1" ]; then
  echo "[demo] ===== 3) Fig. 2 compile-time benchmark ($(uptime | sed 's/.*load/load/')) ====="
  python3 /ungar_osrr/compile_bench.py "$B" "${BENCH_N:-30,150,390}" "${BENCH_NR:-4,8}" || fail=1
fi
echo "[demo] host after: $(uptime)"
if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
