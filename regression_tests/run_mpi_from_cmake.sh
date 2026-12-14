#!/usr/bin/env bash

set -euo pipefail

map_by_node=0
while (( $# > 0 )); do
  case "$1" in
    --map-by-node)
      map_by_node=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--map-by-node] BUILD_DIRECTORY RANKS BINARY [ARGUMENT ...]" >&2
      exit 2
      ;;
    *)
      break
      ;;
  esac
done

if (( $# < 3 )); then
  echo "Usage: $0 [--map-by-node] BUILD_DIRECTORY RANKS BINARY [ARGUMENT ...]" >&2
  exit 2
fi

build_directory="$1"
requested_ranks="$2"
shift 2
binary="$1"
shift

if [[ ! "${requested_ranks}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid MPI rank count: ${requested_ranks}" >&2
  exit 2
fi

cache_file="${build_directory}/CMakeCache.txt"
if [[ ! -r "${cache_file}" ]]; then
  echo "CMake cache not found: ${cache_file}" >&2
  exit 2
fi

mpi_launcher=""
rank_flag=""
preflags_value=""
postflags_value=""

while IFS='=' read -r cache_key cache_value; do
  case "${cache_key}" in
    MPIEXEC_EXECUTABLE:*) mpi_launcher="${cache_value}" ;;
    MPIEXEC_NUMPROC_FLAG:*) rank_flag="${cache_value}" ;;
    MPIEXEC_PREFLAGS:*) preflags_value="${cache_value}" ;;
    MPIEXEC_POSTFLAGS:*) postflags_value="${cache_value}" ;;
  esac
done < "${cache_file}"

if [[ -z "${mpi_launcher}" || ! -x "${mpi_launcher}" ]]; then
  echo "Configured MPI launcher is not executable: ${mpi_launcher:-unset}" >&2
  exit 2
fi

if [[ -z "${rank_flag}" ]]; then
  echo "MPIEXEC_NUMPROC_FLAG is missing from ${cache_file}" >&2
  exit 2
fi

preflags=()
postflags=()
if [[ -n "${preflags_value}" ]]; then
  IFS=';' read -r -a preflags <<< "${preflags_value}"
fi
if [[ -n "${postflags_value}" ]]; then
  IFS=';' read -r -a postflags <<< "${postflags_value}"
fi

map_flags=()
if (( map_by_node )); then
  launcher_base="$(basename "${mpi_launcher}")"
  launcher_version="$("${mpi_launcher}" --version 2>&1 || true)"
  case "${launcher_base}:${launcher_version}" in
    srun:*)
      # srun honors SLURM's --distribution=cyclic directly
      ;;
    *:*Open\ MPI*|*:*OpenRTE*|*:*PRRTE*)
      map_flags=(--map-by node)
      ;;
    *:*Intel*MPI*|*:*HYDRA*|*:*MPICH*)
      if [[ "${SLURM_NNODES:-0}" =~ ^[1-9][0-9]*$ ]]; then
        ppn=$(( (requested_ranks + SLURM_NNODES - 1) / SLURM_NNODES ))
        map_flags=(-ppn "${ppn}")
      fi
      ;;
  esac
fi

if [[ -n "${THUNDER_RUN_INFO:-}" ]]; then
  printf 'MPI launcher: %s\nMPI requested ranks: %s\n' \
    "${mpi_launcher}" "${requested_ranks}" >> "${THUNDER_RUN_INFO}"
fi

exec "${mpi_launcher}" "${map_flags[@]}" "${rank_flag}" "${requested_ranks}" \
  "${preflags[@]}" "${binary}" "${postflags[@]}" "$@"
