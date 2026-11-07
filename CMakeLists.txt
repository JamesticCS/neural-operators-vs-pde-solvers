cmake_minimum_required(VERSION 3.24)

# Default to Release (MSVC single-config generators otherwise default to Debug)
if(NOT DEFINED CMAKE_BUILD_TYPE AND NOT DEFINED CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()

project(pdesolvers VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(PDE_BUILD_TESTS "Build the Catch2 test suite" ON)
option(PDE_BUILD_PYTHON "Build the pybind11 module" ON)
option(PDE_USE_OPENMP "Parallelise batch generation with OpenMP" ON)

include(FetchContent)

# Header-only FFT
FetchContent_Declare(pocketfft
  URL https://github.com/mreineck/pocketfft/archive/2b80f5e8f323e5c5f5aa8f4f579265d9c364728d.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(pocketfft)

# Header-only sparse linear algebra (Darcy). SOURCE_SUBDIR points at a directory with
# no CMakeLists.txt, so only the headers are fetched and Eigen's own build is skipped.
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  SOURCE_SUBDIR headers-only
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(eigen)

add_library(pdecore STATIC
  cpp/common/version.cpp)
target_include_directories(pdecore PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
target_include_directories(pdecore SYSTEM PUBLIC ${pocketfft_SOURCE_DIR} ${eigen_SOURCE_DIR})
target_compile_definitions(pdecore PUBLIC
  PDE_VERSION="${PROJECT_VERSION}"
  POCKETFFT_NO_MULTITHREADING
  EIGEN_DONT_PARALLELIZE)       # parallelism is over samples, not inside one solve

if(MSVC)
  target_compile_options(pdecore PUBLIC /W4 /permissive- /bigobj)
else()
  target_compile_options(pdecore PUBLIC -Wall -Wextra)
endif()

if(PDE_USE_OPENMP)
  if(MSVC)
    # MSVC's own runtime (vcomp, OpenMP 2.0: signed loop indices, no min/max reductions).
    # Not /openmp:llvm: that runtime refuses to start in a process where PyTorch has already
    # loaded Intel's libiomp5 (OMP Error #15), and the experiments use both.
    target_compile_options(pdecore PUBLIC /openmp)
    target_compile_definitions(pdecore PUBLIC PDE_HAVE_OPENMP)
  else()
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(pdecore PUBLIC OpenMP::OpenMP_CXX)
      target_compile_definitions(pdecore PUBLIC PDE_HAVE_OPENMP)
    endif()
  endif()
endif()

if(PDE_BUILD_TESTS)
  FetchContent_Declare(Catch2
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.7.1.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(Catch2)
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(CTest)
  include(Catch)
  file(GLOB PDE_TEST_SOURCES CONFIGURE_DEPENDS cpp/tests/*.cpp)
  add_executable(pde_tests ${PDE_TEST_SOURCES})
  target_link_libraries(pde_tests PRIVATE pdecore Catch2::Catch2WithMain)
  catch_discover_tests(pde_tests)
endif()

if(PDE_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  if(NOT pybind11_DIR)
    execute_process(
      COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir
      OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(pdesolvers bindings/module.cpp)
  target_link_libraries(pdesolvers PRIVATE pdecore)
  install(TARGETS pdesolvers DESTINATION .)
endif()
