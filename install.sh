#!/usr/bin/env bash
set -euo pipefail

REPO="original-el8/astrolabe"
BIN_NAME="astrolabe"
INSTALL_DIR="${ASTROLABE_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${ASTROLABE_VERSION:-latest}"
FROM_SOURCE="${ASTROLABE_FROM_SOURCE:-0}"

bold() { printf '\033[1m%s\033[0m\n' "$*"; }
info() { printf '\033[36m•\033[0m %s\n' "$*"; }
ok()   { printf '\033[32m✓\033[0m %s\n' "$*"; }
warn() { printf '\033[33m!\033[0m %s\n' "$*"; }
err()  { printf '\033[31m✗\033[0m %s\n' "$*" >&2; exit 1; }

detect_target() {
  local os arch
  os="$(uname -s | tr '[:upper:]' '[:lower:]')"
  arch="$(uname -m)"

  case "$os" in
    linux)  os="linux" ;;
    darwin) os="darwin" ;;
    *) err "Unsupported OS: $os (supported: linux, darwin)" ;;
  esac

  case "$arch" in
    x86_64|amd64)   arch="x86_64" ;;
    aarch64|arm64)  arch="aarch64" ;;
    *) err "Unsupported architecture: $arch (supported: x86_64, aarch64)" ;;
  esac

  printf '%s-%s' "$os" "$arch"
}

try_prebuilt() {
  local target="$1"
  local tmpdir="$2"
  local asset="${BIN_NAME}-${target}.tar.gz"
  local url

  if [ "$VERSION" = "latest" ]; then
    url="https://github.com/${REPO}/releases/latest/download/${asset}"
  else
    url="https://github.com/${REPO}/releases/download/${VERSION}/${asset}"
  fi

  info "Checking for prebuilt binary (${asset})..."
  if curl -fsSL --retry 2 --connect-timeout 5 -o "${tmpdir}/${asset}" "$url" 2>/dev/null; then
    tar -xzf "${tmpdir}/${asset}" -C "$tmpdir"
    if [ -f "${tmpdir}/${BIN_NAME}" ]; then
      mkdir -p "$INSTALL_DIR"
      install -m 755 "${tmpdir}/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}"
      return 0
    fi
  fi
  return 1
}

build_from_source() {
  local tmpdir="$1"

  if ! command -v cargo >/dev/null 2>&1; then
    err "No prebuilt binary found for this platform and 'cargo' is not installed.
Install Rust first:  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
Then re-run this installer."
  fi
  if ! command -v git >/dev/null 2>&1; then
    err "'git' is required to build from source."
  fi

  info "Building ${BIN_NAME} from source (this takes ~30-60s)..."
  local ref_args=(--depth 1)
  if [ "$VERSION" != "latest" ]; then
    ref_args+=(--branch "$VERSION")
  fi
  git clone "${ref_args[@]}" "https://github.com/${REPO}.git" "${tmpdir}/src"
  cargo build --manifest-path "${tmpdir}/src/Cargo.toml" --release
  mkdir -p "$INSTALL_DIR"
  install -m 755 "${tmpdir}/src/target/release/${BIN_NAME}" "${INSTALL_DIR}/${BIN_NAME}"
}

main() {
  bold "🧭 Installing Astrolabe (${REPO})"
  command -v curl >/dev/null 2>&1 || err "'curl' is required."
  command -v tar  >/dev/null 2>&1 || err "'tar' is required."

  local target tmpdir
  target="$(detect_target)"
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tmpdir"' EXIT

  if [ "$FROM_SOURCE" != "1" ] && try_prebuilt "$target" "$tmpdir"; then
    ok "Installed prebuilt ${BIN_NAME} (${target}) -> ${INSTALL_DIR}/${BIN_NAME}"
  else
    if [ "$FROM_SOURCE" != "1" ]; then
      warn "Prebuilt binary not available for ${target}; falling back to source build."
    fi
    build_from_source "$tmpdir"
    ok "Built and installed ${BIN_NAME} -> ${INSTALL_DIR}/${BIN_NAME}"
  fi

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      warn "${INSTALL_DIR} is not in your PATH."
      printf '  Add this to your shell rc (~/.bashrc or ~/.zshrc):\n'
      printf '    export PATH="%s:$PATH"\n' "$INSTALL_DIR"
      ;;
  esac

  if "${INSTALL_DIR}/${BIN_NAME}" --version >/dev/null 2>&1; then
    ok "Ready: $("${INSTALL_DIR}/${BIN_NAME}" --version)"
  fi
  info "Launch the TUI with: astrolabe"
}

main "$@"
