#!/usr/bin/env bash
# 用法：bash tools/sync.sh "commit message"
# 提交本地改动并推送到 huawei2 上的工作区（远端设置了 receive.denyCurrentBranch=updateInstead）。
set -euo pipefail
cd "$(dirname "$0")/.."
msg="${1:-sync $(date '+%Y-%m-%d %H:%M')}"
git add -A
if ! git diff --cached --quiet; then
  git commit -q -m "$msg"
fi
git push -q huawei2 main
echo "已同步到 huawei2:/mnt/liyang/xingqinghua/MCVLA ($(git rev-parse --short HEAD))"
