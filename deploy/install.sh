#!/usr/bin/env bash
# Isolated, CPU-only Linux install. Does not open DDS or change existing envs.
set -euo pipefail
unset PYTHONPATH
deploy_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -e "$deploy_root/.venv" || -e "$deploy_root/vendor" ]]; then
  echo 'Destination already exists; preserve it and install in a fresh CHOREO checkout.' >&2
  exit 2
fi
read -r sdk_revision cyclone_version cyclone_revision < <(python3 "$deploy_root/contracts.py")
command -v cmake >/dev/null
command -v git >/dev/null
mkdir -p "$deploy_root/vendor"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  base_python=$PYTHON_BIN
elif command -v python3.11 >/dev/null; then
  base_python=python3.11
else
  command -v curl >/dev/null
  curl --proto '=https' --tlsv1.2 -LsSf \
    https://astral.sh/uv/0.12.6/install.sh | \
    env UV_UNMANAGED_INSTALL="$deploy_root/vendor/uv-bin" sh
  export UV_PYTHON_INSTALL_DIR="$deploy_root/vendor/python"
  export UV_CACHE_DIR="$deploy_root/vendor/uv-cache"
  "$deploy_root/vendor/uv-bin/uv" venv --seed --python 3.11 "$deploy_root/.venv"
  base_python="$deploy_root/.venv/bin/python"
fi
"$base_python" -c 'import sys; assert sys.version_info[:2] == (3,11), "Python 3.11 required"'
git clone --depth 1 --branch "$cyclone_version" https://github.com/eclipse-cyclonedds/cyclonedds.git "$deploy_root/vendor/cyclonedds"
test "$(git -C "$deploy_root/vendor/cyclonedds" rev-parse HEAD)" = "$cyclone_revision"
cmake -S "$deploy_root/vendor/cyclonedds" -B "$deploy_root/vendor/cyclonedds-build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$deploy_root/vendor/cyclonedds-install" \
  -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF
cmake --build "$deploy_root/vendor/cyclonedds-build" --parallel 2
cmake --install "$deploy_root/vendor/cyclonedds-build"
if [[ ! -e "$deploy_root/.venv" ]]; then
  "$base_python" -m venv "$deploy_root/.venv"
fi
export CYCLONEDDS_HOME="$deploy_root/vendor/cyclonedds-install"
"$deploy_root/.venv/bin/python" -m pip install -r "$deploy_root/requirements.txt"
"$deploy_root/.venv/bin/python" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$deploy_root/.venv/bin/python" -m pip install --no-deps -e \
  "git+https://github.com/unitreerobotics/unitree_sdk2_python.git@${sdk_revision}#egg=unitree_sdk2py"
"$deploy_root/python" -m pip freeze > "$deploy_root/vendor/installed-requirements.txt"
"$deploy_root/python" -m pip check
