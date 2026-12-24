cmake_minimum_required(VERSION 3.20)
project(relativistic_nea_engine VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(NEA_ENABLE_CUDA "Build the CUDA thermal and LOV kernels" OFF)
option(NEA_CUDA_EMULATE "Also build _core_emu, which runs the CUDA kernels on the CPU for testing" OFF)

# Never enable -ffast-math: IAS15 relies on compensated summation.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wno-unknown-pragmas -fno-fast-math)
endif()

find_package(OpenMP)
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
                  OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
endif()

find_path(ERFA_INCLUDE_DIR erfa.h REQUIRED)
find_library(ERFA_LIBRARY NAMES erfa REQUIRED)

add_library(nea_core STATIC
  src/ephemeris_spk.cpp
  src/eih_1pn.cpp
  src/ias15.cpp
  src/timescales.cpp
  src/mesh.cpp
  src/thermal_pde.cpp
  src/rotational_tidal.cpp
  src/srp_airburst.cpp
  analysis/orbit_determination.cpp
  analysis/bplane_keyholes.cpp
  analysis/deflection_lambert.cpp)
target_include_directories(nea_core PUBLIC include src ${ERFA_INCLUDE_DIR})
target_link_libraries(nea_core PUBLIC ${ERFA_LIBRARY})
if(OpenMP_CXX_FOUND)
  target_link_libraries(nea_core PUBLIC OpenMP::OpenMP_CXX)
endif()

if(NEA_ENABLE_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  add_library(nea_cuda STATIC src/thermal_pde.cu analysis/bplane_keyholes.cu)
  target_include_directories(nea_cuda PUBLIC include)
  target_compile_definitions(nea_cuda PUBLIC NEA_WITH_CUDA)
  target_link_libraries(nea_cuda PUBLIC nea_core)
endif()

pybind11_add_module(_core src/bindings.cpp)
target_link_libraries(_core PRIVATE nea_core)
if(NEA_ENABLE_CUDA)
  target_link_libraries(_core PRIVATE nea_cuda)
endif()
set_target_properties(_core PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/nea_engine)

if(NEA_CUDA_EMULATE)
  set(NEA_KERNELS src/thermal_pde.cu analysis/bplane_keyholes.cu)
  set_source_files_properties(${NEA_KERNELS} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xc++")
  pybind11_add_module(_core_emu src/bindings.cpp ${NEA_KERNELS})
  target_include_directories(_core_emu BEFORE PRIVATE tests/cuda_emulation)
  target_compile_definitions(_core_emu PRIVATE NEA_WITH_CUDA NEA_CUDA_EMULATE NEA_MODULE_NAME=_core_emu)
  target_link_libraries(_core_emu PRIVATE nea_core)
  set_target_properties(_core_emu PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/nea_engine)
endif()
