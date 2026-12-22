#!/usr/bin/env bash
# A second copy of a study cache, for when GitHub deletes the Actions cache (nx3-v1 was lost in December 2026 and
# took hours to rebuild). Encrypted releases cache-<name>-<run id> of the private amit8f/edge-lab repo, like the news
# backup (deploy/news_restore.sh). The newest two complete copies are kept. Rotating ALPACA_API_SECRET_KEY makes old
# copies unreadable: save again after a rotation.
# Usage: bash deploy/cache_backup.sh save|restore <name> <dir>   (needs EVIDENCE_TOKEN and ALPACA_API_SECRET_KEY)
set -euo pipefail
mode=${1:?save or restore}; name=${2:?name}; dir=${3:?dir}
repo=${BACKUP_REPO:-amit8f/edge-lab}
[[ -n "${EVIDENCE_TOKEN:-}" && -n "${ALPACA_API_SECRET_KEY:-}" ]] || { echo "::error::cache backup needs EVIDENCE_TOKEN and ALPACA_API_SECRET_KEY"; exit 1; }
export GH_TOKEN="$EVIDENCE_TOKEN"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Complete copies only, oldest first: the checksum file is uploaded last, so a copy without it was cut off.
# The name must be followed by a run id, so "nx3" never matches a copy named "nx3-something".
copies() {
  gh api --paginate "repos/$repo/releases?per_page=100" \
    --jq '.[] | select(any(.assets[]; .name == "parts.sha256")) | .created_at + " " + .tag_name' \
    | sort | awk '{print $2}' | { grep -E "^cache-$name-[0-9]+$" || true; }
}

case "$mode" in
save)
  [[ -n "$(find "$dir" -type f -print -quit 2>/dev/null)" ]] || { echo "::error::nothing to back up in $dir"; exit 1; }
  tag="cache-$name-${GITHUB_RUN_ID:?}"
  # GitHub takes files up to 2 GB, so the archive is split.
  tar -C "$dir" -cf - . | gzip -1 | openssl enc -aes-256-cbc -pbkdf2 -salt -pass env:ALPACA_API_SECRET_KEY \
    | split -b "${PART_BYTES:-1900000000}" - "$tmp/part."
  ( cd "$tmp" && sha256sum part.* > parts.sha256 )
  gh release create "$tag" --repo "$repo" --title "$tag" --notes "Encrypted copy of a study cache (deploy/cache_backup.sh)" "$tmp"/part.*
  gh release upload "$tag" --repo "$repo" "$tmp/parts.sha256"
  echo "saved $tag: $(du -ch "$tmp"/part.* | tail -1 | cut -f1)"
  copies | head -n -2 | while read -r old; do
    gh release delete "$old" --repo "$repo" --yes --cleanup-tag && echo "removed older copy $old"
  done
  ;;
restore)
  if [[ -n "$(find "$dir" -type f -print -quit 2>/dev/null)" ]]; then echo "$dir is already there; nothing to restore"; exit 0; fi
  tag=$(copies | tail -1)
  [[ -n "$tag" ]] || { echo "::warning::$dir is missing and there is no backup of $name yet"; exit 0; }
  gh release download "$tag" --repo "$repo" --dir "$tmp"
  ( cd "$tmp" && sha256sum --quiet -c parts.sha256 ) || { echo "::error::$tag failed its checksum"; exit 1; }
  mkdir -p "$dir"
  cat "$tmp"/part.* | openssl enc -d -aes-256-cbc -pbkdf2 -pass env:ALPACA_API_SECRET_KEY | tar -xzf - -C "$dir"
  echo "restored $dir from $tag"
  ;;
*) echo "::error::mode must be save or restore"; exit 1 ;;
esac
