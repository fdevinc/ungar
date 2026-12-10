---
venue: IROS
year: 2023
repo: fdevinc__ungar
url: https://github.com/fdevinc/ungar
commit: db9cc70
paper: Ungar - A C++ Framework for Real-Time Optimal Control Using Template Metaprogramming
languages: C++20
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/make_timed_examples.py, docker/compile_bench.py, docker/bench/CMakeLists.txt, docker/bench/compile_bench.cpp
base_image: ubuntu:22.04
gpu_required: "no"
data: none
demo: ctest (4 gtest suites + 6 examples incl. quadrotor/rc_car/quadruped NMPC), timed copies of the 3 NMPC examples (codegen, per-step SQP, derivative eval), Fig. 2 compile-time benchmark VariableMap vs VariableLazyMap
run_command: docker build --progress=plain -t osrr/fdevinc__ungar:demo . && docker run --rm --cpus=3 --name osrr_ungar osrr/fdevinc__ungar:demo
result: success
result_detail: "ctest 10/10 passed; NMPC per-step SQP mean 3.3 ms quadrotor, 0.7 ms rc_car, 24.5 ms quadruped (dt 33 ms, real-time); Fig. 2 octocopter N=390 compile 41.9 s VariableMap vs 19.4 s lazy (paper 39 s / 14 s), host load ~20"
fixes: none needed (builds first try with GCC 11); Pinocchio module not built (not used in the paper experiments); added timers in generated copies of the examples and a compile-time benchmark source
image_size: 879 MB
build_minutes: 8
work_minutes: 40
date: "2026-12-07"
---

## Summary

Ungar is a header-only C++20 library that describes optimal-control decision variables as
compile-time hierarchies (Boost.Hana) and maps them over Eigen buffers, with optional CppADCodeGen
autodiff (code generation + JIT compile) and a soft-constrained SQP solver on OSQP. The image
(Ubuntu 22.04, GCC 11, as in the paper) builds the library with tests, examples, logging, autodiff and
optimization ON, all on the first attempt. The demo runs ctest (10/10 pass, including the quadrotor,
RC car and quadruped NMPC examples), timed copies of the three NMPC examples, and the paper's only
quantitative experiment, Fig. 2 (compile times of `VariableMap` vs `VariableLazyMap` for the multirotor
of Listing 3). The compile-time trend matches the paper. The lazy map is cheaper and scales better, and
the octocopter with N=390 took 41.9 s vs 19.4 s here (paper: 39 s vs 14 s) on a heavily loaded host.

## Repository

- Header-only library in `include/ungar` (variable, variable_map, variable_lazy_map, autodiff,
  optimization, rbd). CMake >= 3.20; dependencies are downloaded/built at configure time
  (`external/CMakeLists.txt`). Eigen, Hana and Boost.Preprocessor are bundled zips. spdlog, CppAD,
  CppADCodeGen (fdevinc fork), finite-diff, abseil, OSQP 0.6.3 and osqp-cpp (fdevinc fork) are
  downloaded from GitHub.
- Examples: `example/mpc/{quadrotor,rc_car,quadruped}.example.cpp` (NMPC, N=30, dt=1/30 s, 10 s
  closed-loop simulation). Tests in `test/` (gtest).
- The paper's experiments are a quadruped SRBD locomotion MPC and a collaborative loco-manipulation
  (multi one-armed quadrupeds) MPC. The paper says that "we do not provide the source code for the
  controllers we discuss". The bundled quadruped example is the closest available one. No
  multi-quadrotor or multi-robot example exists in the repository.
- Quantitative claims in the paper: only Fig. 2, compile times for N in {30..390} x NUM_ROTORS in
  {4,6,8}, measured on an i7-11800H. Octocopter with N=390: VariableMap 39 s, VariableLazyMap 14 s.
  The two are similar below N=100. The paper has no tables of MPC solve or derivative timings.
  "Zero runtime overhead" is argued by construction.

## Steps

1. Read the README, CMake, CI workflow (GCC 11/13, Release, all non-Pinocchio options ON) and the
   paper (arXiv 2309.06783 text, extracted with pdftotext).
2. Wrote `docker/bench/CMakeLists.txt`, a top-level project that embeds Ungar via
   `add_subdirectory` (the README's "Embedded" usage) with tests, examples, logging, autodiff and
   optimization ON. It adds `osrr.timed.{quadrotor,rc_car,quadruped}` and `osrr.compile_bench`.
3. `docker/make_timed_examples.py` writes copies of the upstream MPC examples into the build dir. The
   upstream files are not changed. The copies add `std::chrono` timers around the
   codegen+JIT (`MakeFunction` x3, with `recompileLibraries` forced to true), around every
   `SoftSQPOptimizer::Optimize` call (one MPC step), and around one evaluation of the objective
   gradient+Hessian and the eq/ineq constraint Jacobians per step.
4. `docker/bench/compile_bench.cpp` is Listing 3 plus the Section II-B initialization, using either
   map type. `docker/compile_bench.py` reuses the exact CMake compile command from
   `compile_commands.json` (`-O3`, Ungar's `-fconstexpr-*` flags). It recompiles the file with
   `-DBENCH_N/-DBENCH_NR/-DBENCH_LAZY` and times one g++ process (object file only).
5. Dockerfile: `ubuntu:22.04` + build-essential (gcc is also needed at runtime for the CppADCodeGen
   JIT), cmake 3.22, git. `CMAKE_BUILD_PARALLEL_LEVEL=3` and `-j3` are set. The build succeeded on the
   first try in about 8 min (configure with dependency downloads about 100 s). No build fixes were
   needed.
6. Ran `docker run --rm --cpus=3` and got `[demo] RESULT: PASS`.

## Result

The host load (uptime, 16 cores) was about 23-24 at the start, about 20 during the NMPC runs, 15-18
during the compile benchmark, and 18 at the end. The container was limited to `--cpus=3`, and the
examples and compiles are single-threaded.

```
100% tests passed, 0 tests failed out of 10      (quadrotor 32.0 s, quadruped 83.6 s, rc_car 9.2 s incl. codegen)
[demo] --- quadrotor (load average: 23.11, 25.02, 22.02)
[timing] quadrotor codegen+JIT of obj/eqs/ineqs derivatives: 22.294 s
[timing] quadrotor MPC step (SoftSQP Optimize): n=301 mean=3.313 ms median=2.935 ms p95=5.783 ms max=45.573 ms
[timing] quadrotor derivatives (obj grad+Hess, eq/ineq Jac): n=301 mean=0.037 ms median=0.025 ms p95=0.105 ms max=0.261 ms
[demo] --- rc_car (load average: 19.59, 24.08, 21.79)
[timing] rc_car codegen+JIT of obj/eqs/ineqs derivatives: 7.459 s
[timing] rc_car MPC step (SoftSQP Optimize): n=301 mean=0.694 ms median=0.592 ms p95=0.895 ms max=13.133 ms
[timing] rc_car derivatives (obj grad+Hess, eq/ineq Jac): n=301 mean=0.010 ms median=0.009 ms p95=0.018 ms max=0.036 ms
[demo] --- quadruped (load average: 20.10, 24.11, 21.81)
[timing] quadruped codegen+JIT of obj/eqs/ineqs derivatives: 66.652 s
[timing] quadruped MPC step (SoftSQP Optimize): n=301 mean=24.486 ms median=23.887 ms p95=33.300 ms max=39.434 ms
[timing] quadruped derivatives (obj grad+Hess, eq/ineq Jac): n=301 mean=0.347 ms median=0.291 ms p95=0.676 ms max=1.331 ms
[ungar] [info] t = 10.000, obj = 0.952, eqs = 0.000, ineqs = -0.000 (3), z ref = 0.380, z = 0.377, yaw ref = 1.047, yaw = 1.049, grf z = 134.954, 0.000, 135.695, 0.000
[demo] ===== 3) Fig. 2 compile-time benchmark (load average: 15.29, 21.72, 21.15) =====
[bench] summary (compile time [s], single g++ process, -O3):
[bench]    N  NUM_ROTORS  VariableMap  VariableLazyMap
[bench]   30           4          8.3              6.3
[bench]  150           4         15.4              9.5
[bench]  390           4         32.5             15.8
[bench]   30           8          9.1              6.5
[bench]  150           8         19.2             10.7
[bench]  390           8         41.9             19.4
[demo] host after: load average: 18.06, 18.51, 19.87
[demo] RESULT: PASS
```

Comparison with the paper:

- **Fig. 2:** the octocopter with N=390 took 41.9 s with VariableMap and 19.4 s with
  VariableLazyMap; the paper reports 39 s and 14 s. The maps are close at small N (8.3 vs 6.3 s at
  N=30) and diverge at large N. The qualitative claim is reproduced. The absolute values are within
  about 10-40%, which is plausible given the different CPU and a host with load about 15-20.
- **Real-time NMPC:** the paper gives no numeric timings. All three examples solve one MPC step
  well within the 33 ms control period (dt = 1/30 s), single thread, on a loaded host. The
  quadruped's mean is 24.5 ms and its maximum 39 ms, so it occasionally overruns. Derivative
  evaluation through the JIT-compiled CppADCodeGen libraries is sub-millisecond. The closed loops
  track their references: the quadrotor sinusoid in z with yaw, the RC car reaching p = [10, 0.2],
  and the quadruped's pace gait with yaw 1.049 vs reference 1.047 at t = 10 s.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/fdevinc__ungar.git
cd fdevinc__ungar
docker build --progress=plain -t osrr/fdevinc__ungar:demo .
docker run --rm --cpus=3 --name osrr_ungar osrr/fdevinc__ungar:demo          # about 7 min, ends with [demo] RESULT: PASS
# full Fig. 2 grid (21 configs x 2 maps, slow):
docker run --rm --cpus=3 -e BENCH_N=30,90,150,210,270,330,390 -e BENCH_NR=4,6,8 osrr/fdevinc__ungar:demo
# skip the compile benchmark:
docker run --rm --cpus=3 -e SKIP_BENCH=1 osrr/fdevinc__ungar:demo
```

No data is needed. The build needs internet access to GitHub for the dependency archives.

## Limitations / notes

- The paper's two experiments (quadruped SRBD MPC and collaborative loco-manipulation with several
  one-armed quadrupeds) are not released. Only the bundled quadruped, quadrotor and RC-car NMPC
  examples could be run. There is no multi-quadrotor example.
- The paper reports no NMPC timing numbers, so the per-step and derivative timings above are new
  measurements and cannot be compared with published values. Codegen+JIT times (7-67 s) are a one-off
  cost at start-up.
- Fig. 2 was run on a reduced grid (N in {30,150,390}, NUM_ROTORS in {4,8}). The timings come from a
  shared host with load 15-24 on 16 cores, so absolute values are inflated and noisy.
- The Pinocchio module (`UNGAR_ENABLE_PINOCCHIO`, rbd examples and test) was not built. The paper's
  experiments do not use it, and its Boost download comes from boostorg.jfrog.io, which may be
  unreliable.
- CPU only; no GPU involved.
