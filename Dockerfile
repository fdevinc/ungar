# Ungar (IROS 2023) - header-only C++20 optimal-control framework - OSRR replication image.
#
# Build (CPU only, max 3 parallel jobs; external deps are downloaded by Ungar's CMake):
#   docker build --progress=plain -t osrr/fdevinc__ungar:demo .
#
# Run the headless demo (ctest + timed quadrotor/rc_car/quadruped NMPC + Fig. 2 compile-time
# benchmark VariableMap vs VariableLazyMap); ends with "[demo] RESULT: PASS|FAIL":
#   docker run --rm --cpus=3 --name osrr_ungar osrr/fdevinc__ungar:demo
#   docker run --rm --cpus=3 -e BENCH_N=30,90,150,210,270,330,390 -e BENCH_NR=4,6,8 \
#       --name osrr_ungar osrr/fdevinc__ungar:demo                  # full Fig. 2 grid (slow)
#   docker run --rm --cpus=3 -e SKIP_BENCH=1 --name osrr_ungar osrr/fdevinc__ungar:demo
# Individual programs:
#   docker run --rm --cpus=3 osrr/fdevinc__ungar:demo /ungar_osrr/build/ungar/example/ungar.quadruped.example
#
# Ubuntu 22.04 + GCC 11 = the paper's setup (README: GCC 12 is NOT supported).
# Pinocchio module (UNGAR_ENABLE_PINOCCHIO) is not built: not used by the paper's experiments.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    CMAKE_BUILD_PARALLEL_LEVEL=3

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates python3 unzip procps \
    && rm -rf /var/lib/apt/lists/*

COPY . /ungar
COPY docker/bench /ungar_osrr/bench
COPY docker/run_demo.sh docker/compile_bench.py docker/make_timed_examples.py /ungar_osrr/

RUN mkdir -p /ungar_osrr/build \
    && python3 /ungar_osrr/make_timed_examples.py /ungar/example/mpc /ungar_osrr/build/timed \
    && cmake -S /ungar_osrr/bench -B /ungar_osrr/build \
         -DUNGAR_SOURCE_DIR=/ungar -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /ungar_osrr/build -j3

WORKDIR /ungar_osrr/build
CMD ["/ungar_osrr/run_demo.sh"]
