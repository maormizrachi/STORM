#!/usr/bin/env bash

set -euo pipefail

if (( $# != 1 )); then
  echo "Usage: $0 RUN_MPI_FROM_CMAKE" >&2
  exit 2
fi

launcher_wrapper="$1"
test_directory="$(mktemp -d)"
trap 'rm -rf -- "${test_directory}"' EXIT

build_directory="${test_directory}/build"
fake_launcher="${test_directory}/fake_mpiexec"
actual_arguments="${test_directory}/actual_arguments.txt"
expected_arguments="${test_directory}/expected_arguments.txt"
run_info="${test_directory}/run_info.txt"
mkdir -p "${build_directory}"

cat > "${fake_launcher}" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "${FAKE_MPI_ARGUMENTS_FILE}"
LAUNCHER
chmod +x "${fake_launcher}"

cat > "${build_directory}/CMakeCache.txt" <<CACHE
MPIEXEC_EXECUTABLE:FILEPATH=${fake_launcher}
MPIEXEC_NUMPROC_FLAG:STRING=-n
MPIEXEC_PREFLAGS:STRING=--bootstrap;slurm
MPIEXEC_POSTFLAGS:STRING=--post;post value
CACHE

FAKE_MPI_ARGUMENTS_FILE="${actual_arguments}" THUNDER_RUN_INFO="${run_info}" \
  bash "${launcher_wrapper}" "${build_directory}" 16 /bin/true "application argument"

cat > "${expected_arguments}" <<'EXPECTED'
-n
16
--bootstrap
slurm
/bin/true
--post
post value
application argument
EXPECTED

diff -u "${expected_arguments}" "${actual_arguments}"
grep -Fx "MPI launcher: ${fake_launcher}" "${run_info}" >/dev/null
grep -Fx "MPI requested ranks: 16" "${run_info}" >/dev/null

if bash "${launcher_wrapper}" "${test_directory}/missing" 16 /bin/true \
    >/dev/null 2>&1; then
  echo "Launcher wrapper accepted a missing CMake cache" >&2
  exit 1
fi

# Test --map-by-node with an Open MPI launcher
ompi_launcher="${test_directory}/fake_ompi"
cat > "${ompi_launcher}" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--version" ]]; then
  echo "mpiexec (OpenRTE) 4.1.6"
  exit 0
fi
printf '%s\n' "$@" > "${FAKE_MPI_ARGUMENTS_FILE}"
LAUNCHER
chmod +x "${ompi_launcher}"

ompi_build="${test_directory}/build_ompi"
mkdir -p "${ompi_build}"
cat > "${ompi_build}/CMakeCache.txt" <<CACHE
MPIEXEC_EXECUTABLE:FILEPATH=${ompi_launcher}
MPIEXEC_NUMPROC_FLAG:STRING=-n
CACHE

FAKE_MPI_ARGUMENTS_FILE="${actual_arguments}" \
  bash "${launcher_wrapper}" --map-by-node "${ompi_build}" 48 /bin/true

cat > "${expected_arguments}" <<'EXPECTED'
--map-by
node
-n
48
/bin/true
EXPECTED
diff -u "${expected_arguments}" "${actual_arguments}"

# Test --map-by-node with an Intel MPI / Hydra launcher
impi_launcher="${test_directory}/fake_impi"
cat > "${impi_launcher}" <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
if [[ "${1:-}" == "--version" ]]; then
  echo "Intel(R) MPI Library for Linux* OS, Version 2021.13"
  exit 0
fi
printf '%s\n' "$@" > "${FAKE_MPI_ARGUMENTS_FILE}"
LAUNCHER
chmod +x "${impi_launcher}"

impi_build="${test_directory}/build_impi"
mkdir -p "${impi_build}"
cat > "${impi_build}/CMakeCache.txt" <<CACHE
MPIEXEC_EXECUTABLE:FILEPATH=${impi_launcher}
MPIEXEC_NUMPROC_FLAG:STRING=-n
CACHE

SLURM_NNODES=16 FAKE_MPI_ARGUMENTS_FILE="${actual_arguments}" \
  bash "${launcher_wrapper}" --map-by-node "${impi_build}" 48 /bin/true

cat > "${expected_arguments}" <<'EXPECTED'
-ppn
3
-n
48
/bin/true
EXPECTED
diff -u "${expected_arguments}" "${actual_arguments}"
