// OSRR replication: compile-time benchmark of Fig. 2 of the Ungar IROS 2023 paper.
// Builds the multirotor decision variables of Listing 3 and instantiates either a
// VariableMap (BENCH_LAZY=0) or a VariableLazyMap (BENCH_LAZY=1), then performs the
// initialization of Section II-B. N and NUM_ROTORS are set with -DBENCH_N / -DBENCH_NR.
#include "ungar/variable_lazy_map.hpp"
#include "ungar/variable_map.hpp"

#ifndef BENCH_N
#define BENCH_N 30
#endif
#ifndef BENCH_NR
#define BENCH_NR 4
#endif
#ifndef BENCH_LAZY
#define BENCH_LAZY 0
#endif
#define OSRR_CAT_(a, b) a##b
#define OSRR_CAT(a, b) OSRR_CAT_(a, b)

int main() {
    using namespace Ungar;
    constexpr auto N          = OSRR_CAT(BENCH_N, _c);
    constexpr auto NUM_ROTORS = OSRR_CAT(BENCH_NR, _c);

    UNGAR_VARIABLE(position, 3);
    UNGAR_VARIABLE(orientation, Q);
    UNGAR_VARIABLE(linear_velocity, 3);
    UNGAR_VARIABLE(b_angular_velocity, 3);
    UNGAR_VARIABLE(rotor_speed, 1);

    UNGAR_VARIABLE(x) <<= (position, orientation, linear_velocity, b_angular_velocity);
    UNGAR_VARIABLE(X) <<= (N + 1_c) * x;
    UNGAR_VARIABLE(u) <<= NUM_ROTORS * rotor_speed;
    UNGAR_VARIABLE(U) <<= N * u;
    UNGAR_VARIABLE(decision_variables) <<= (X, U);

    static_assert(x.Size() == 13);
    static_assert(decision_variables.Size() == 13 * (BENCH_N + 1) + BENCH_NR * BENCH_N);

#if BENCH_LAZY
    VectorXr underlying{decision_variables.Size()};
    auto vars = MakeVariableLazyMap(underlying, decision_variables);
#else
    auto vars = MakeVariableMap<real_t>(decision_variables);
#endif
    vars.Get(X).setZero();
    for (auto k = 0; k < N + 1; ++k) {
        vars.Get(orientation, k).setIdentity();
    }
    vars.Get(U).setZero();
    std::printf("decision_variables.Size() = %d, |q0| = %.1f\n",
                static_cast<int>(decision_variables.Size()),
                vars.Get(orientation, 0).norm());
    return 0;
}
