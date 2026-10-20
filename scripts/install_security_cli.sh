#!/usr/bin/env bash
# <NOT_REVIEWED>
# Install pinned gitleaks + actionlint into DEST (default: .tools/bin).
# Verifies SHA256 against known-good release checksums. No curl|sh installers.
set -euo pipefail

DEST="${1:-${DEST:-.tools/bin}}"
mkdir -p "$DEST"
# CDPATH is cleared so a relative DEST resolves against this directory only.
DEST="$(CDPATH= cd -- "$DEST" && pwd)"

GITLEAKS_VER="8.30.1"
GITLEAKS_TGZ="gitleaks_${GITLEAKS_VER}_linux_x64.tar.gz"
GITLEAKS_SHA="551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb"
GITLEAKS_URL="https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VER}/${GITLEAKS_TGZ}"

ACTIONLINT_VER="1.7.12"
ACTIONLINT_TGZ="actionlint_${ACTIONLINT_VER}_linux_amd64.tar.gz"
ACTIONLINT_SHA="8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8"
ACTIONLINT_URL="https://github.com/rhysd/actionlint/releases/download/v${ACTIONLINT_VER}/${ACTIONLINT_TGZ}"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

download_verify_extract() {
  local url="$1" sha="$2" tgz_name="$3" bin_name="$4"
  local tgz="$tmpdir/$tgz_name"
  curl -fsSL "$url" -o "$tgz"
  echo "${sha}  ${tgz}" | sha256sum -c -
  tar -xzf "$tgz" -C "$tmpdir" "$bin_name"
  install -m 0755 "$tmpdir/$bin_name" "$DEST/$bin_name"
}

download_verify_extract "$GITLEAKS_URL" "$GITLEAKS_SHA" "$GITLEAKS_TGZ" gitleaks
download_verify_extract "$ACTIONLINT_URL" "$ACTIONLINT_SHA" "$ACTIONLINT_TGZ" actionlint

echo "Installed to $DEST:"
"$DEST/gitleaks" version
"$DEST/actionlint" -version
