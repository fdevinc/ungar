#!/usr/bin/env python3
"""OSRR replication: create timed copies of example/mpc/*.example.cpp (upstream untouched).

Adds std::chrono timers around (a) the CppADCodeGen code generation + JIT compilation of the
OCP derivatives, (b) every SoftSQPOptimizer::Optimize call (one MPC step), and (c) one
evaluation of objective gradient/Hessian and constraint Jacobians per MPC step. Prints a
summary line '[timing] ...' at the end. Forces recompileLibraries=true so code generation is
always measured.
"""
import pathlib, re, sys

src_dir, out_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)
HELPER = r'''
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
namespace osrr {
using clk = std::chrono::steady_clock;
inline double ms(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
inline void report(const char* name, std::vector<double> v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    double s = 0; for (double x : v) s += x;
    std::printf("[timing] %s: n=%zu mean=%.3f ms median=%.3f ms p95=%.3f ms max=%.3f ms\n", name,
                v.size(), s / v.size(), v[v.size() / 2], v[(size_t)(0.95 * (v.size() - 1))], v.back());
}
}  // namespace osrr
'''
for f in ["quadrotor", "rc_car", "quadruped"]:
    s = (src_dir / f"{f}.example.cpp").read_text()
    s = s.replace('#include "ungar/variable_map.hpp"', '#include "ungar/variable_map.hpp"\n' + HELPER, 1)
    s = re.sub(r"const bool recompileLibraries = (true|false);",
               "const bool recompileLibraries = true;\n    const auto osrr_cg0 = osrr::clk::now();", s, 1)
    anchor = "    /*======================================================================================*/\n    /*~~~~~~~~~~~~~|            PART IV"
    assert anchor in s, f
    s = s.replace(anchor, '    std::printf("[timing] %s codegen+JIT of obj/eqs/ineqs derivatives: %.3f s\\n", "' + f +
                  '", osrr::ms(osrr_cg0, osrr::clk::now()) / 1e3);\n    std::vector<double> osrr_solve, osrr_deriv;\n' + anchor, 1)
    call = "        variables_.Get(decision_variables) = optimizer.Optimize(ocp, variables_.Get());"
    assert call in s, f
    s = s.replace(call, """        const auto osrr_t0 = osrr::clk::now();
""" + call + """
        const auto osrr_t1 = osrr::clk::now();
        {
            const auto& osrr_xp = variables_.Get();
            volatile double osrr_sink = 0.0;
            osrr_sink = osrr_sink + ocp.objective.Jacobian(osrr_xp).sum();
            osrr_sink = osrr_sink + ocp.objective.Hessian(osrr_xp).sum();
            osrr_sink = osrr_sink + ocp.equalityConstraints.Jacobian(osrr_xp).sum();
            osrr_sink = osrr_sink + ocp.inequalityConstraints.Jacobian(osrr_xp).sum();
        }
        const auto osrr_t2 = osrr::clk::now();
        osrr_solve.push_back(osrr::ms(osrr_t0, osrr_t1));
        osrr_deriv.push_back(osrr::ms(osrr_t1, osrr_t2));""", 1)
    idx = s.rfind("    return 0;")
    s = s[:idx] + f'    osrr::report("{f} MPC step (SoftSQP Optimize)", osrr_solve);\n' \
        f'    osrr::report("{f} derivatives (obj grad+Hess, eq/ineq Jac)", osrr_deriv);\n' + s[idx:]
    (out_dir / f"{f}.cpp").write_text(s)
    print("wrote", out_dir / f"{f}.cpp")
