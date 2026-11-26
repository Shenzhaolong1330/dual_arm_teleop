#!/usr/bin/env bash
# Run on the NUC. --check is read-only; normal startup enables the arms.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launcher="$script_dir/start_nero_server.sh"
controller="${NERO_CARTESIAN_SERVO:-ik_direct}"
case "$controller" in
    ik_direct|differential|legacy) ;;
    *) echo "Unknown Nero controller: $controller" >&2; exit 2 ;;
esac
if [[ ! -f "$launcher" ]]; then
    echo "找不到 NUC 启动入口：$launcher" >&2
    echo '请在 NUC 上运行：bash /home/dc/szl_ws/start_nero_servo.sh' >&2
    exit 1
fi
# sudo changes HOME to /root. Locate the sibling launcher by this file's
# directory, and keep the server owned by the invoking operator for cleanup.
if [[ "$(id -u)" == 0 && -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
    exec sudo -H -u "$SUDO_USER" -- env NERO_CARTESIAN_SERVO="$controller" NERO_RECOVER_SOFTWARE_ESTOP=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 bash "$launcher" "$@"
fi
export NERO_CARTESIAN_SERVO="$controller"
export NERO_RECOVER_SOFTWARE_ESTOP=1
# These are tiny 6x7 solves. Avoid separate NumPy/SciPy/OpenMP thread pools
# competing with the two servo workers and CAN feedback readers.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
if [[ "${1:-}" != --check && "${1:-}" != --help && "${1:-}" != -h ]]; then
    echo "Nero controller: $controller"
    echo '启动将按需恢复软件急停并使能双臂；不自动回 Home、不操作夹爪。'
fi
exec bash "$launcher" "$@"
