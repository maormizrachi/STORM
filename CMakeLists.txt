cmake_minimum_required(VERSION 3.14)

# For MPI builds, use the compiler wrappers from the active environment when
# the caller has not selected compilers explicitly.  This must happen before
# project(): vendor compiler environments may add a different MPI's headers
# through CPATH, while FindMPI (which runs later) selects the active MPI
# libraries.  Compiling through the wrapper keeps headers, libraries, and the
# launcher from the same MPI installation.  Explicit compiler settings and
# toolchain files remain authoritative.
if(STORM_WITH_MPI AND NOT CMAKE_TOOLCHAIN_FILE)
  if(NOT CMAKE_CXX_COMPILER)
    unset(_storm_mpi_cxx_wrapper CACHE)
    find_program(_storm_mpi_cxx_wrapper NAMES mpicxx mpic++ mpiCC
        NO_CMAKE_PATH NO_CMAKE_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH)
    if(_storm_mpi_cxx_wrapper)
      set(CMAKE_CXX_COMPILER "${_storm_mpi_cxx_wrapper}"
          CACHE FILEPATH "C++ compiler selected from the active MPI wrapper")
    endif()
  endif()

  if(NOT CMAKE_C_COMPILER)
    unset(_storm_mpi_c_wrapper CACHE)
    find_program(_storm_mpi_c_wrapper NAMES mpicc
        NO_CMAKE_PATH NO_CMAKE_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH)
    if(_storm_mpi_c_wrapper)
      set(CMAKE_C_COMPILER "${_storm_mpi_c_wrapper}"
          CACHE FILEPATH "C compiler selected from the active MPI wrapper")
    endif()
  endif()
endif()

project(STORM
  VERSION 1.0.0
  LANGUAGES CXX C
  DESCRIPTION "Scalable Three-dimensional Optimized RDMA Monte Carlo"
)

include(CTest)

if(CMAKE_CXX_COMPILER_ID MATCHES "^(Intel|IntelLLVM)$")
  add_compile_options(-fp-model precise)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
  set(CMAKE_CXX_STANDARD 17 CACHE STRING "")
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)

  # --- Compiler flags (aligned with RICH/config/compiler_flags.cmake) ---

  # Release: -O2, minimal debug info.
  set(CMAKE_C_FLAGS_RELEASE   "-O2 -DNDEBUG -g1" CACHE STRING "" FORCE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG -g1" CACHE STRING "" FORCE)

  # Debug: no optimisation, full debug info
  set(CMAKE_C_FLAGS_DEBUG   "-O0 -g3 -gdwarf-3" CACHE STRING "" FORCE)
  set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g3 -gdwarf-3 -D_GLIBCXX_ASSERTIONS" CACHE STRING "" FORCE)

  # Common flags for all build types
  string(APPEND CMAKE_CXX_FLAGS " -fno-omit-frame-pointer")
  string(APPEND CMAKE_CXX_FLAGS " -fstrict-aliasing")
  string(APPEND CMAKE_CXX_FLAGS " -fno-common")
  string(APPEND CMAKE_CXX_FLAGS " -rdynamic")
  string(APPEND CMAKE_CXX_FLAGS " -DOMPI_SKIP_MPICXX")

  string(APPEND CMAKE_C_FLAGS " -fno-omit-frame-pointer")
  string(APPEND CMAKE_C_FLAGS " -fstrict-aliasing")
  string(APPEND CMAKE_C_FLAGS " -fno-common")
  string(APPEND CMAKE_C_FLAGS " -rdynamic")
endif()

# ---------- Options ----------
option(STORM_WITH_MPI    "Build with MPI support"  OFF)
option(STORM_NO_IBV      "Disable IBV auto-detection (InfiniBand Verbs)" OFF)
option(STORM_NO_OFI      "Disable OFI auto-detection (OpenFabrics Interfaces / libfabric)" OFF)
option(STORM_WITH_VTK    "Build with VTK support for mesh output (requires MadVoro VTK headers)" OFF)
option(STORM_WITH_HDF5   "Build with HDF5 support" OFF)
option(STORM_BUILD_EXAMPLES "Build example programs" OFF)
option(STORM_WITH_COMPTON "Build internal CMMC Compton support" ON)
option(STORM_MONTECARLO_POLARIZATION
       "Carry linear polarization (Stokes Q/U) on Monte Carlo packets" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# ---------- External dependencies directory ----------
# STORM root first so its headers take priority over identically-named deps headers
include_directories("${CMAKE_CURRENT_SOURCE_DIR}")
if(NOT DEFINED STORM_DEPS_DIR)
  set(STORM_DEPS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps")
endif()
if(IS_DIRECTORY "${STORM_DEPS_DIR}")
  get_filename_component(_deps "${STORM_DEPS_DIR}" ABSOLUTE)
  include_directories("${_deps}")
endif()

if(NOT DEFINED STORM_MADVORO_DIR)
  set(STORM_MADVORO_DIR "${STORM_DEPS_DIR}/MadVoro")
endif()
if(NOT DEFINED STORM_MADCART_DIR)
  set(STORM_MADCART_DIR "${STORM_DEPS_DIR}/MadCart")
endif()
if(NOT DEFINED STORM_MESH_DECOMPOSER_DIR)
  set(STORM_MESH_DECOMPOSER_DIR "${STORM_DEPS_DIR}/MeshDecomposer3D")
endif()

# STORM headers use stable dependency prefixes such as MadVoro/... even when
# a parent project stores the dependency under a different directory name.
# Build-tree aliases preserve those public include paths without adding
# symlinks to the parent project's source tree.
set(_storm_dependency_includes "${CMAKE_CURRENT_BINARY_DIR}/storm_dependency_includes")
file(MAKE_DIRECTORY "${_storm_dependency_includes}")

function(storm_add_dependency_alias alias_name dependency_dir)
  if(NOT IS_DIRECTORY "${dependency_dir}")
    message(FATAL_ERROR "STORM dependency ${alias_name} not found at ${dependency_dir}")
  endif()
  set(alias_path "${_storm_dependency_includes}/${alias_name}")
  if(EXISTS "${alias_path}" OR IS_SYMLINK "${alias_path}")
    file(REMOVE "${alias_path}")
  endif()
  file(CREATE_LINK "${dependency_dir}" "${alias_path}" SYMBOLIC)
endfunction()

storm_add_dependency_alias("MadVoro" "${STORM_MADVORO_DIR}")
storm_add_dependency_alias("MadCart" "${STORM_MADCART_DIR}")
storm_add_dependency_alias("MeshDecomposer3D" "${STORM_MESH_DECOMPOSER_DIR}")
include_directories("${_storm_dependency_includes}")
include_directories("${STORM_MADVORO_DIR}")
if(IS_DIRECTORY "${STORM_MADVORO_DIR}/range/finders")
  include_directories("${STORM_MADVORO_DIR}/range/finders")
endif()

# ---------- Required dependencies ----------
find_package(Boost 1.74.0 REQUIRED)
find_package(OpenMP QUIET)

# ---------- Optional dependencies ----------
if(STORM_WITH_MPI)
  # Prefer the MPI wrapper selected by the caller's PATH.  FindMPI otherwise
  # gives vendor-specific environment hints (for example a stale MPI_HOME)
  # precedence over the loaded toolchain, which can link one MPI while the
  # matching launcher on PATH belongs to another.  An explicitly supplied
  # MPI_CXX_COMPILER remains authoritative.
  if(NOT MPI_CXX_COMPILER)
    find_program(_storm_mpi_cxx_wrapper NAMES mpicxx mpic++ mpiCC)
    if(_storm_mpi_cxx_wrapper)
      set(MPI_CXX_COMPILER "${_storm_mpi_cxx_wrapper}"
          CACHE FILEPATH "MPI C++ compiler wrapper" FORCE)
      get_filename_component(_storm_mpi_bin_dir
          "${_storm_mpi_cxx_wrapper}" DIRECTORY)
      find_program(_storm_mpi_launcher NAMES mpiexec mpirun
          HINTS "${_storm_mpi_bin_dir}" NO_DEFAULT_PATH)
      if(_storm_mpi_launcher AND NOT MPIEXEC_EXECUTABLE)
        set(MPIEXEC_EXECUTABLE "${_storm_mpi_launcher}"
            CACHE FILEPATH "MPI launcher matching the selected wrapper" FORCE)
      endif()
    endif()
  endif()
  find_package(MPI 2.0 REQUIRED COMPONENTS CXX)
endif()

# --- Helper: derive prefix hints from LD_LIBRARY_PATH ---
# CMake does not search LD_LIBRARY_PATH, so we strip trailing /lib or /lib64
# from each entry and offer the parent directories as HINTS.
set(_ld_prefixes "")
if(DEFINED ENV{LD_LIBRARY_PATH})
  string(REPLACE ":" ";" _ld_dirs "$ENV{LD_LIBRARY_PATH}")
  foreach(_d IN LISTS _ld_dirs)
    get_filename_component(_parent "${_d}" DIRECTORY)
    list(APPEND _ld_prefixes "${_parent}")
  endforeach()
  list(REMOVE_DUPLICATES _ld_prefixes)
endif()

set(STORM_WITH_IBV OFF)
if(STORM_WITH_MPI AND NOT STORM_NO_IBV)
  find_library(IBVERBS_LIBRARY ibverbs HINTS ${_ld_prefixes} PATH_SUFFIXES lib lib64)
  if(IBVERBS_LIBRARY)
    set(STORM_WITH_IBV ON)
    message(STATUS "Found libibverbs: ${IBVERBS_LIBRARY} — IBV support enabled")
  else()
    message(STATUS "libibverbs not found — IBV support disabled (P2P/MPI-RMA fallback available)")
  endif()
endif()
if(STORM_NO_IBV)
  message(STATUS "IBV explicitly disabled via STORM_NO_IBV")
endif()

set(STORM_WITH_OFI OFF)
if(STORM_WITH_MPI AND NOT STORM_NO_OFI)
  set(_ofi_hints "")
  if(DEFINED ENV{FABRIC_ROOT})
    list(APPEND _ofi_hints "$ENV{FABRIC_ROOT}")
  endif()
  if(DEFINED ENV{FABRIC_DIR})
    list(APPEND _ofi_hints "$ENV{FABRIC_DIR}")
  endif()
  # Try pkg-config (Cray modules set PKG_CONFIG_PATH but not FABRIC_ROOT)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(_OFI_PC QUIET fabric)
    if(_OFI_PC_FOUND AND _OFI_PC_PREFIX)
      list(APPEND _ofi_hints "${_OFI_PC_PREFIX}")
    endif()
  endif()
  # Also try prefixes derived from LD_LIBRARY_PATH
  list(APPEND _ofi_hints ${_ld_prefixes})
  find_library(FABRIC_LIBRARY fabric HINTS ${_ofi_hints} PATH_SUFFIXES lib lib64)
  find_path(FABRIC_INCLUDE_DIR rdma/fabric.h HINTS ${_ofi_hints} PATH_SUFFIXES include)
  if(FABRIC_LIBRARY AND FABRIC_INCLUDE_DIR)
    set(STORM_WITH_OFI ON)
    message(STATUS "Found libfabric: ${FABRIC_LIBRARY} — OFI support enabled")
  else()
    message(STATUS "libfabric not found — OFI support disabled")
  endif()
endif()
if(STORM_NO_OFI)
  message(STATUS "OFI explicitly disabled via STORM_NO_OFI")
endif()

if(STORM_WITH_VTK)
  find_package(VTK 9.3.0 REQUIRED
    COMPONENTS CommonCore CommonColor FiltersGeneral FiltersSources IOXML InteractionStyle
  )
  if(STORM_WITH_MPI)
    find_package(VTK REQUIRED COMPONENTS IOParallelXML ParallelMPI)
  endif()
endif()

if(STORM_WITH_HDF5)
  set(HDF5_PREFER_PARALLEL ${STORM_WITH_MPI})
  find_package(HDF5 1.8.0 REQUIRED COMPONENTS CXX HL)
endif()

# ---------- Library sources ----------
set(STORM_SOURCES "")

if(STORM_WITH_MPI)
  list(APPEND STORM_SOURCES
    utils/RankSync.cpp
    manager/parallel/ReallocationAgent.cpp
  )
  if(EXISTS "${_deps}/mpi_utils/AmountManager.cpp")
    list(APPEND STORM_SOURCES "${_deps}/mpi_utils/AmountManager.cpp")
  endif()
  if(EXISTS "${_deps}/rma/DistributedMutex.cpp")
    list(APPEND STORM_SOURCES "${_deps}/rma/DistributedMutex.cpp")
  endif()
  if(STORM_WITH_IBV AND EXISTS "${_deps}/rma/IBVContext.cpp")
    list(APPEND STORM_SOURCES "${_deps}/rma/IBVContext.cpp")
  endif()
  if(STORM_WITH_OFI AND EXISTS "${_deps}/rma/OFIContext.cpp")
    list(APPEND STORM_SOURCES "${_deps}/rma/OFIContext.cpp")
  endif()
endif()

if(STORM_WITH_HDF5 AND EXISTS "${STORM_MADVORO_DIR}/io/hdf5/hdf5_utils.cpp")
  list(APPEND STORM_SOURCES "${STORM_MADVORO_DIR}/io/hdf5/hdf5_utils.cpp")
endif()

if(STORM_SOURCES)
  add_library(storm ${STORM_SOURCES})
else()
  add_library(storm INTERFACE)
endif()

target_include_directories(storm INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/deps>
  $<BUILD_INTERFACE:${_storm_dependency_includes}>
  $<BUILD_INTERFACE:${STORM_MADVORO_DIR}>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(storm INTERFACE Boost::boost)
option(STORM_OPTIMIZE_CPU_TRANSPORT
  "Optimize CPU transport for x86-64-v3 (requires AVX2-compatible execution nodes)" OFF)
if(STORM_OPTIMIZE_CPU_TRANSPORT)
  if(VOLT_HAS_KOKKOS OR NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
    message(FATAL_ERROR "STORM_OPTIMIZE_CPU_TRANSPORT requires a CPU-only GNU or Clang build")
  endif()
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-march=x86-64-v3" STORM_COMPILER_HAS_X86_64_V3)
  if(NOT STORM_COMPILER_HAS_X86_64_V3)
    message(FATAL_ERROR "The compiler does not support -march=x86-64-v3")
  endif()
  # Keep Voronoi predicate arithmetic unfused. ISA tuning with the default
  # contraction setting fails mesh construction on Crooked Pipe.
  target_compile_options(storm INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-march=x86-64-v3>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  target_compile_definitions(storm INTERFACE STORM_CPU_VECTOR_INTERSECTION)
endif()
# VOLT: the wave transport's loops run serially, on host threads or on a GPU, as the feature storm.transport is
# configured at run time. Inside RICH, RICH adds VOLT first; standalone, install_deps.sh clones it.
if(NOT TARGET VOLT::volt)
  if(EXISTS "${STORM_DEPS_DIR}/VOLT/CMakeLists.txt")
    add_subdirectory("${STORM_DEPS_DIR}/VOLT" "${CMAKE_BINARY_DIR}/deps/VOLT")
  else()
    find_package(VOLT CONFIG REQUIRED)
  endif()
endif()
get_target_property(_storm_target_type storm TYPE)
if(_storm_target_type STREQUAL "INTERFACE_LIBRARY")
  set(_storm_scope INTERFACE)
else()
  set(_storm_scope PUBLIC)
endif()
target_link_libraries(storm ${_storm_scope} VOLT::volt_host)

# The wave transport's loops (wave/*.cpp) are STORM's only VOLT stages: the only files that link VOLT::volt, so
# with a CUDA or HIP Kokkos the only ones Kokkos' compiler sees. They share storm's settings, and are compiled for
# the application's particles: Particle<STORM_POINT_TYPE>, declared in STORM_POINT_HEADER. (A function: the
# examples built without MPI make one of their own, see examples/CMakeLists.txt.)
set(STORM_POINT_TYPE "Vector3D" CACHE STRING "The particles' point type (a plain struct of x, y, z)")
set(STORM_POINT_HEADER "examples/Vector3D.hpp" CACHE STRING "The header that declares STORM_POINT_TYPE")
function(storm_add_wave_library name)
  add_library(${name} STATIC
    "${STORM_SOURCE_DIR}/wave/GreyIMCData.cpp"
    "${STORM_SOURCE_DIR}/wave/WaveComb.cpp"
    "${STORM_SOURCE_DIR}/wave/WaveSources.cpp"
    "${STORM_SOURCE_DIR}/wave/WaveTransport.cpp")
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${name} PRIVATE $<TARGET_PROPERTY:storm,INTERFACE_INCLUDE_DIRECTORIES>)
  target_compile_definitions(${name} PRIVATE $<TARGET_PROPERTY:storm,INTERFACE_COMPILE_DEFINITIONS>)
  target_compile_definitions(${name} PRIVATE "STORM_POINT_TYPE=${STORM_POINT_TYPE}"
                             "STORM_POINT_HEADER=\"${STORM_POINT_HEADER}\"")
  target_compile_options(${name} PRIVATE $<TARGET_PROPERTY:storm,INTERFACE_COMPILE_OPTIONS>)
  target_link_libraries(${name} PRIVATE VOLT::volt Boost::boost)
  if(STORM_WITH_MPI)
    target_link_libraries(${name} PRIVATE MPI::MPI_CXX)
  endif()
  if(VOLT_HAS_KOKKOS AND "HIP" IN_LIST Kokkos_DEVICES)
    target_compile_options(${name} PRIVATE -fno-optimize-sibling-calls)
  endif()
endfunction()
storm_add_wave_library(storm_wave)
target_link_libraries(storm ${_storm_scope} storm_wave)

if(STORM_MONTECARLO_POLARIZATION)
  # Gates the Stokes state on Particle and the whole of radiation/Polarization.hpp.
  # RICH defines the same macro from its own RICH_MONTECARLO_POLARIZATION option;
  # defining it from both sides is harmless (identical -D), and this option is what
  # lets a standalone STORM build -- and STORM's own regression tests -- exercise
  # polarized transport without RICH.
  if(STORM_SOURCES)
    target_compile_definitions(storm PUBLIC MONTECARLO_POLARIZATION)
  else()
    target_compile_definitions(storm INTERFACE MONTECARLO_POLARIZATION)
  endif()
endif()

if(STORM_WITH_MPI)
  target_compile_definitions(storm PUBLIC STORM_WITH_MPI MADVORO_WITH_MPI RICH_MPI SPATIAL_DS_WITH_MPI __WITH_MPI)
  target_link_libraries(storm PUBLIC MPI::MPI_CXX)
  add_library(storm_static_physics_compile_test OBJECT EXCLUDE_FROM_ALL
    examples/static_physics_compile.cpp)
  target_link_libraries(storm_static_physics_compile_test PRIVATE storm)
endif()

if(BUILD_TESTING)
  add_executable(storm_counter_rng_test tests/counter_rng_test.cpp)
  target_link_libraries(storm_counter_rng_test PRIVATE storm)
  add_test(NAME storm_counter_rng_test COMMAND storm_counter_rng_test)

  if(STORM_MONTECARLO_POLARIZATION)
    add_executable(storm_polarized_thomson_kernel_test tests/polarized_thomson_kernel_test.cpp)
    target_link_libraries(storm_polarized_thomson_kernel_test PRIVATE storm)
    add_test(NAME storm_polarized_thomson_kernel_test COMMAND storm_polarized_thomson_kernel_test)
  endif()

  add_executable(storm_postprocess_weight_split_test tests/postprocess_weight_split_test.cpp)
  target_link_libraries(storm_postprocess_weight_split_test PRIVATE storm)
  add_test(NAME storm_postprocess_weight_split_test COMMAND storm_postprocess_weight_split_test)

  add_executable(storm_ddmc_interface_test tests/ddmc_interface_test.cpp)
  target_link_libraries(storm_ddmc_interface_test PRIVATE storm)
  add_test(NAME storm_ddmc_interface_test COMMAND storm_ddmc_interface_test)

  add_test(NAME storm_mpi_launcher_config_test
    COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_mpi_from_cmake_test.sh"
            "${CMAKE_CURRENT_SOURCE_DIR}/regression_tests/run_mpi_from_cmake.sh")

  if(STORM_WITH_MPI)
    add_executable(storm_reallocation_agent_test tests/reallocation_agent_test.cpp)
    target_link_libraries(storm_reallocation_agent_test PRIVATE storm)
    add_test(NAME storm_reallocation_agent_test
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
              ${MPIEXEC_PREFLAGS} $<TARGET_FILE:storm_reallocation_agent_test>
              ${MPIEXEC_POSTFLAGS})
    set_tests_properties(storm_reallocation_agent_test PROPERTIES
      PROCESSORS 4
      TIMEOUT 15)
  endif()
endif()

set(STORM_CMMC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/CMMC/src")
set(STORM_CMMC_REVISION
  "091281f09257c4a5127fa5c3af237d4caf8ebfad")
message(STATUS "STORM CMMC revision: ${STORM_CMMC_REVISION}")
add_library(storm_cmmc STATIC
  radiation/compton/CMMCComptonBackend.cpp)
target_link_libraries(storm_cmmc PUBLIC Boost::boost VOLT::volt_host)

if(STORM_WITH_COMPTON)
  if(NOT EXISTS "${STORM_CMMC_DIR}/compton_matrix_mc.cpp")
    message(FATAL_ERROR
      "Compton support requires the pinned CMMC submodule at "
      "${STORM_CMMC_DIR}. Run git submodule update --init --recursive")
  endif()
  target_sources(storm_cmmc PRIVATE
    "${STORM_CMMC_DIR}/compton_matrix_mc.cpp"
    radiation/compton/ComptonDetailedBalance.cpp)
  target_include_directories(storm_cmmc PRIVATE "${STORM_CMMC_DIR}")
  target_include_directories(storm INTERFACE
    $<BUILD_INTERFACE:${STORM_CMMC_DIR}>)
  target_compile_definitions(storm_cmmc PRIVATE STORM_WITH_COMPTON)
  if(STORM_WITH_MPI)
    target_compile_definitions(storm_cmmc PRIVATE STORM_WITH_MPI)
    target_link_libraries(storm_cmmc PUBLIC MPI::MPI_CXX)
  endif()
  target_compile_definitions(storm INTERFACE STORM_WITH_COMPTON)

  # MACE deterministic Compton tables (submodule deps/MACE, branch
  # cpp-library-mpi).  MACE is C++23; only storm_mace's own translation unit
  # sees it, so STORM keeps its language standard.
  set(STORM_MACE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/MACE")
  if(NOT EXISTS "${STORM_MACE_DIR}/src/compton_table/compton_table.hpp")
    message(FATAL_ERROR
      "Compton support requires the MACE submodule (branch cpp-library-mpi) at "
      "${STORM_MACE_DIR}. Run git submodule update --init --recursive")
  endif()
  set(MACE_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
  set(MACE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(MACE_ENABLE_MPI ${STORM_WITH_MPI} CACHE BOOL "" FORCE)
  set(MACE_PLANCK_INTEGRAL_HEADER "${STORM_CMMC_DIR}/planck_integral/planck_integral.hpp"
      CACHE FILEPATH "" FORCE)
  add_subdirectory("${STORM_MACE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/mace" EXCLUDE_FROM_ALL)
  add_library(storm_mace STATIC
    radiation/compton/ComptonMasterTable.cpp
    radiation/compton/MACEComptonBackend.cpp)
  set_target_properties(storm_mace PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
  target_include_directories(storm_mace PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  # PRIVATE: the C++23 requirement and MACE's include paths stay in storm_mace.
  if(STORM_WITH_MPI)
    target_compile_definitions(storm_mace PRIVATE STORM_WITH_MPI)
    target_link_libraries(storm_mace PRIVATE mace_table_mpi)
  else()
    target_link_libraries(storm_mace PRIVATE mace_core)
  endif()
  # EnforceComptonDetailedBalance lives in storm_cmmc (CMMC's units and Planck integrals).
  target_link_libraries(storm_mace PRIVATE storm_cmmc)

  # Optional C HDF5 support for collapsing the shipped master Compton HDF5 table.
  # Parent projects (e.g. RICH) pass STORM_COMPTON_HDF5_INCLUDE_DIRS and
  # STORM_COMPTON_HDF5_LIBRARIES; standalone STORM builds probe HDF5 C directly.
  set(_storm_compton_hdf5_enabled OFF)
  if(DEFINED STORM_COMPTON_HDF5_INCLUDE_DIRS AND DEFINED STORM_COMPTON_HDF5_LIBRARIES)
    set(_storm_compton_hdf5_enabled ON)
    target_include_directories(storm_mace PRIVATE ${STORM_COMPTON_HDF5_INCLUDE_DIRS})
    target_link_libraries(storm_mace PRIVATE ${STORM_COMPTON_HDF5_LIBRARIES})
  else()
    find_package(HDF5 QUIET COMPONENTS C)
    if(HDF5_FOUND)
      set(_storm_compton_hdf5_enabled ON)
      target_include_directories(storm_mace PRIVATE ${HDF5_INCLUDE_DIRS})
      target_link_libraries(storm_mace PRIVATE ${HDF5_C_LIBRARIES})
    endif()
  endif()
  if(_storm_compton_hdf5_enabled)
    target_compile_definitions(storm_mace PRIVATE STORM_WITH_COMPTON_HDF5)
    message(STATUS "STORM MACE Compton HDF5 master table support: enabled")
  else()
    message(STATUS "STORM MACE Compton HDF5 master table support: disabled (C HDF5 not found)")
  endif()

  if(NOT DEFINED STORM_DEFAULT_COMPTON_MASTER_TABLE)
    get_filename_component(_storm_default_master_h5
      "${CMAKE_CURRENT_SOURCE_DIR}/../../data/compton/mace_compton_master_128g_64T_12a.h5" ABSOLUTE)
    set(STORM_DEFAULT_COMPTON_MASTER_TABLE "${_storm_default_master_h5}")
  endif()
  target_compile_definitions(storm_mace PRIVATE
    "STORM_DEFAULT_COMPTON_MASTER_TABLE=\"${STORM_DEFAULT_COMPTON_MASTER_TABLE}\"")

  # Utility & unit test for master Compton HDF5 conversion and collapse verification.
  if(_storm_compton_hdf5_enabled)
    add_executable(convert_compton_master_h5 EXCLUDE_FROM_ALL
      tools/convert_compton_master_h5.cpp)
    set_target_properties(convert_compton_master_h5 PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
    target_include_directories(convert_compton_master_h5 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(convert_compton_master_h5 PRIVATE storm_mace mace_core)
    if(OpenMP_CXX_FOUND)
      target_link_libraries(convert_compton_master_h5 PRIVATE OpenMP::OpenMP_CXX)
      target_link_options(convert_compton_master_h5 PRIVATE "SHELL:${OpenMP_CXX_FLAGS}")
    endif()
  endif()

  add_executable(storm_compton_master_collapse_test EXCLUDE_FROM_ALL
    tests/compton_master_collapse_test.cpp)
  set_target_properties(storm_compton_master_collapse_test PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
  target_include_directories(storm_compton_master_collapse_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(storm_compton_master_collapse_test PRIVATE storm_mace mace_core)
  if(STORM_WITH_MPI)
    target_compile_definitions(storm_compton_master_collapse_test PRIVATE STORM_WITH_MPI)
    target_link_libraries(storm_compton_master_collapse_test PRIVATE MPI::MPI_CXX)
  endif()
  if(OpenMP_CXX_FOUND)
    target_link_libraries(storm_compton_master_collapse_test PRIVATE OpenMP::OpenMP_CXX)
    target_link_options(storm_compton_master_collapse_test PRIVATE "SHELL:${OpenMP_CXX_FLAGS}")
  endif()
  if(BUILD_TESTING)
    if(STORM_WITH_MPI)
      add_test(NAME storm_compton_master_collapse_test
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:storm_compton_master_collapse_test>
                ${MPIEXEC_POSTFLAGS})
      set_tests_properties(storm_compton_master_collapse_test PROPERTIES PROCESSORS 2 TIMEOUT 30)
    else()
      add_test(NAME storm_compton_master_collapse_test
        COMMAND storm_compton_master_collapse_test)
      set_tests_properties(storm_compton_master_collapse_test PROPERTIES TIMEOUT 30)
    endif()
  endif()
else()
  message(STATUS "STORM Compton support disabled")
endif()
get_target_property(_storm_type storm TYPE)
if(_storm_type STREQUAL "INTERFACE_LIBRARY")
  target_link_libraries(storm INTERFACE storm_cmmc)
  if(TARGET storm_mace)
    target_link_libraries(storm INTERFACE storm_mace)
  endif()
else()
  target_link_libraries(storm PUBLIC storm_cmmc)
  if(TARGET storm_mace)
    target_link_libraries(storm PUBLIC storm_mace)
  endif()
endif()

if(STORM_WITH_IBV)
  target_compile_definitions(storm PUBLIC __WITH_IBV)
  target_link_libraries(storm PUBLIC ${IBVERBS_LIBRARY})
endif()

if(STORM_WITH_OFI)
  target_compile_definitions(storm PUBLIC __WITH_OFI)
  target_include_directories(storm PUBLIC ${FABRIC_INCLUDE_DIR})
  target_compile_options(storm PUBLIC
    "$<$<COMPILE_LANGUAGE:C>:-I${FABRIC_INCLUDE_DIR}>"
    "$<$<COMPILE_LANGUAGE:CXX>:-I${FABRIC_INCLUDE_DIR}>"
  )
  target_link_libraries(storm PUBLIC ${FABRIC_LIBRARY})
endif()

# RDMA queues in GPU memory (EasyRMA's EASYRMA_WITH_GPU) when the wave transport can run on a GPU, over OFI
set(STORM_RDMA_GPU OFF)
if(STORM_WITH_OFI AND VOLT_HAS_KOKKOS)
  find_package(Kokkos CONFIG QUIET) # VOLT found it in its own directory: here for Kokkos_DEVICES
  if(Kokkos_DEVICES MATCHES "HIP")
    find_package(hip REQUIRED)
    target_compile_definitions(storm ${_storm_scope} EASYRMA_WITH_GPU)
    target_link_libraries(storm ${_storm_scope} hip::host)
    set(STORM_RDMA_GPU ON)
  elseif(Kokkos_DEVICES MATCHES "CUDA")
    find_package(CUDAToolkit REQUIRED)
    target_compile_definitions(storm ${_storm_scope} EASYRMA_WITH_GPU EASYRMA_GPU_CUDA)
    target_link_libraries(storm ${_storm_scope} CUDA::cudart)
    set(STORM_RDMA_GPU ON)
  endif()
endif()

message(STATUS "STORM RDMA backends: IBV=${STORM_WITH_IBV}, OFI=${STORM_WITH_OFI}, GPU memory=${STORM_RDMA_GPU}")

if(STORM_WITH_VTK)
  target_compile_definitions(storm PUBLIC MADVORO_WITH_VTK)
  target_link_libraries(storm PUBLIC ${VTK_LIBRARIES})
  get_target_property(_storm_vtk_target_type storm TYPE)
  if(NOT _storm_vtk_target_type STREQUAL "INTERFACE_LIBRARY")
    vtk_module_autoinit(TARGETS storm MODULES ${VTK_LIBRARIES})
  endif()
endif()

if(STORM_WITH_HDF5)
  target_compile_definitions(storm PUBLIC STORM_WITH_HDF5 MADVORO_WITH_HDF5)
  target_include_directories(storm PUBLIC ${HDF5_INCLUDE_DIRS})
  target_link_libraries(storm PUBLIC ${HDF5_LIBRARIES})
endif()

# ---------- Examples ----------
if(STORM_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ---------- Install & export (skip when embedded) ----------
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/storm
    FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h"
    PATTERN ".git" EXCLUDE
    PATTERN "examples" EXCLUDE
    PATTERN "cmake" EXCLUDE
  )

  set(_storm_export_targets storm storm_wave storm_cmmc)
  if(TARGET storm_mace)
    list(APPEND _storm_export_targets storm_mace)
    if(TARGET mace_core)
      get_target_property(_mace_core_inc mace_core INTERFACE_INCLUDE_DIRECTORIES)
      if(_mace_core_inc)
        set(_mace_core_build_inc "")
        foreach(_inc IN LISTS _mace_core_inc)
          if(_inc MATCHES "^\\$<")
            list(APPEND _mace_core_build_inc "${_inc}")
          else()
            list(APPEND _mace_core_build_inc "$<BUILD_INTERFACE:${_inc}>")
          endif()
        endforeach()
        set_target_properties(mace_core PROPERTIES
          INTERFACE_INCLUDE_DIRECTORIES "${_mace_core_build_inc}")
      endif()
      list(APPEND _storm_export_targets mace_core)
    endif()
    if(TARGET mace_table_mpi)
      list(APPEND _storm_export_targets mace_table_mpi)
    endif()
  endif()

  install(TARGETS ${_storm_export_targets} EXPORT STORMTargets)
  install(EXPORT STORMTargets
    NAMESPACE STORM::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/STORM
  )

  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/STORMConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/STORMConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/STORM
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/STORMConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
  )

  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/STORMConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/STORMConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/STORM
  )
endif()
