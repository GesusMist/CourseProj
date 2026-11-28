#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
revision=99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d
target=third_party/Ctrl-World
mkdir -p third_party
if [[ ! -e "$target" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout https://github.com/Robert-gyj/Ctrl-World.git "$target"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$target" checkout --detach "$revision"
fi
[[ "$(git -C "$target" rev-parse HEAD)" == "$revision" ]] || { printf 'Wrong upstream revision\n' >&2; exit 1; }
[[ -z "$(git -C "$target" status --porcelain --untracked-files=no)" ]] || { printf 'Upstream has local edits; preserving them and stopping\n' >&2; exit 1; }
printf 'Pinned upstream verified: %s\n' "$revision"
