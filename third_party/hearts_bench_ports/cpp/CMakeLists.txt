# Builds _bruno_rollout (search-bot's rollout loop in C++) into the package
# directory third_party/hearts_bench_ports/. Separate from the repo's main
# CMakeLists so the ported code stays self-contained.
#
#   cmake -S third_party/hearts_bench_ports/cpp -B third_party/hearts_bench_ports/cpp/build ^
#         -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
#   cmake --build third_party/hearts_bench_ports/cpp/build --config Release
cmake_minimum_required(VERSION 3.14)
project(BrunoRollout CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_bruno_rollout bruno_rollout.cpp)
# Bit-exact doubles: no FMA contraction, no reassociation.
if(MSVC)
  target_compile_options(_bruno_rollout PRIVATE /fp:strict /O2)
else()
  target_compile_options(_bruno_rollout PRIVATE -O2 -ffp-contract=off -fno-fast-math)
endif()
set_target_properties(_bruno_rollout PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_CURRENT_SOURCE_DIR}/..)
