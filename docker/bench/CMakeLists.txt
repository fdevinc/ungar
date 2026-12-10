# OSRR replication: top-level project embedding Ungar (README "Embedded" usage) with
# tests + examples ON, plus timed copies of the MPC examples and the compile benchmark.
cmake_minimum_required(VERSION 3.20)
project(ungar_osrr CXX C)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
enable_testing()

set(UNGAR_BUILD_TESTS ON CACHE BOOL "" FORCE)
set(UNGAR_BUILD_EXAMPLES ON CACHE BOOL "" FORCE)
set(UNGAR_ENABLE_LOGGING ON CACHE BOOL "" FORCE)
set(UNGAR_ENABLE_AUTODIFF ON CACHE BOOL "" FORCE)
set(UNGAR_ENABLE_OPTIMIZATION ON CACHE BOOL "" FORCE)
add_subdirectory(${UNGAR_SOURCE_DIR} ungar)

foreach(ex quadrotor rc_car quadruped)
  add_executable(osrr.timed.${ex} ${CMAKE_CURRENT_BINARY_DIR}/timed/${ex}.cpp)
  target_link_libraries(osrr.timed.${ex} ungar::ungar)
endforeach()

add_executable(osrr.compile_bench compile_bench.cpp)
target_link_libraries(osrr.compile_bench ungar::ungar)
