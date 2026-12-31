#!/bin/bash
# Usage: ./push_to_github.sh <project_folder> <repo_url> [branch=main]
# Run on the machine that HAS the folder (your cluster). Code only: features, runs, checkpoints, logs are ignored.
set -euo pipefail
[ $# -ge 2 ] || { echo "usage: $0 <project_folder> <repo_url> [branch]"; exit 1; }
DIR="$1"; URL="$2"; BR="${3:-main}"
cd "$DIR"
git config user.name  >/dev/null || { echo "set once: git config --global user.name 'Your Name'"; exit 1; }
git config user.email >/dev/null || { echo "set once: git config --global user.email 'you@example.com'"; exit 1; }

if [ ! -f .gitignore ]; then
cat > .gitignore <<'IGN'
dataset/
runs/
roc_export/
__pycache__/
*.pyc
logs/
slurm-*.out
IGN
fi

[ -d .git ] || git init -q
git checkout -q -B "$BR"
git add -A
BIG=$(git diff --cached --name-only | while read -r f; do [ -f "$f" ] && [ "$(stat -c %s "$f")" -gt 20000000 ] && echo "$f"; done || true)
if [ -n "$BIG" ]; then echo "STOP: files over 20 MB staged:"; echo "$BIG"; echo "add them to .gitignore, then rerun"; exit 1; fi
echo "Files to be committed: $(git diff --cached --name-only | wc -l)"
git diff --cached --name-only | head -60
git commit -q -m "Initial commit" || echo "(nothing new to commit)"
git remote remove origin 2>/dev/null || true
git remote add origin "$URL"
git push -u origin "$BR"