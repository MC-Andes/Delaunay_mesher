#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ENV_DIR="$PROJECT_DIR/.venv"
DEPS_DIR="$PROJECT_DIR/.deps"
GSL_VERSION="2.8"
GSL_SHA256="6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190"
NEPER_VERSION="5.0.0"

jobs_available() {
  if command -v sysctl >/dev/null 2>&1; then
    sysctl -n hw.logicalcpu 2>/dev/null || echo 4
  elif command -v getconf >/dev/null 2>&1; then
    getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4
  else
    echo 4
  fi
}

file_sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

echo "[1/4] Creando el entorno Python local"
python3 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
"$ENV_DIR/bin/python" -m pip install -r "$PROJECT_DIR/requirements.txt"
mkdir -p "$DEPS_DIR"

echo "[2/4] Instalando GSL $GSL_VERSION dentro del mismo entorno"
if [[ ! -x "$ENV_DIR/bin/gsl-config" ]]; then
  GSL_ARCHIVE="$DEPS_DIR/gsl-$GSL_VERSION.tar.gz"
  GSL_SOURCE="$DEPS_DIR/gsl-$GSL_VERSION"
  if [[ ! -f "$GSL_ARCHIVE" ]]; then
    curl -L --fail --retry 3 \
      -o "$GSL_ARCHIVE" \
      "https://ftp.gnu.org/gnu/gsl/gsl-$GSL_VERSION.tar.gz"
  fi
  ACTUAL_SHA256="$(file_sha256 "$GSL_ARCHIVE")"
  if [[ "$ACTUAL_SHA256" != "$GSL_SHA256" ]]; then
    echo "Checksum incorrecto para $GSL_ARCHIVE" >&2
    exit 1
  fi
  if [[ ! -x "$GSL_SOURCE/configure" ]]; then
    tar -xzf "$GSL_ARCHIVE" -C "$DEPS_DIR"
  fi
  (
    cd "$GSL_SOURCE"
    ./configure --prefix="$ENV_DIR" --disable-shared --enable-static
    make -j"$(jobs_available)"
    make install
  )
fi

echo "[3/4] Compilando Neper $NEPER_VERSION dentro del mismo entorno"
if [[ ! -x "$ENV_DIR/bin/neper" ]] || \
   [[ "$("$ENV_DIR/bin/neper" --version 2>/dev/null)" != "$NEPER_VERSION" ]]; then
  NEPER_SOURCE="$DEPS_DIR/neper"
  NEPER_BUILD="$DEPS_DIR/neper-build"
  if [[ ! -d "$NEPER_SOURCE/.git" ]]; then
    git clone --branch "v$NEPER_VERSION" --depth 1 \
      https://github.com/neperfepx/neper.git "$NEPER_SOURCE"
  fi

  OPENMP_HEADER="$NEPER_SOURCE/src/neut/neut_mesh/neut_mesh_op/neut_mesh_op_.h"
  if ! grep -q "#ifdef HAVE_OPENMP" "$OPENMP_HEADER"; then
    patch -d "$NEPER_SOURCE" -p1 \
      < "$PROJECT_DIR/patches/neper-5.0.0-no-openmp.patch"
  fi

  PATH="$ENV_DIR/bin:$PATH" GSL_DIR="$ENV_DIR" \
    "$ENV_DIR/bin/cmake" \
      -S "$NEPER_SOURCE/src" \
      -B "$NEPER_BUILD" \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$ENV_DIR" \
      -DCMAKE_INSTALL_TYPE=NoPost \
      -DHAVE_OPENMP=OFF \
      -DENABLE_OPENMP=OFF \
      -DFORCE_BUILTIN_LIBSCOTCH=ON \
      -DBUILD_TESTING=OFF
  PATH="$ENV_DIR/bin:$PATH" \
    "$ENV_DIR/bin/cmake" --build "$NEPER_BUILD" --parallel "$(jobs_available)"
  "$ENV_DIR/bin/cmake" --install "$NEPER_BUILD"
fi

echo "[4/4] Verificando el entorno"
PATH="$ENV_DIR/bin:$PATH" "$ENV_DIR/bin/python" -c \
  'import gmsh, meshio, numpy; print("Python OK; Gmsh API", gmsh.__version__)'
PATH="$ENV_DIR/bin:$PATH" neper --version
PATH="$ENV_DIR/bin:$PATH" gmsh --version
"$ENV_DIR/bin/gsl-config" --version

echo
echo "Entorno listo. Activelo con: source .venv/bin/activate"
