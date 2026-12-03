#!/usr/bin/env bash
# 等 GitHub 匿名配额恢复后把语料补全（fastapi 的 100 条 issue 只拿到 42 条），再跑一次全量导入。
# 用法：bash scripts/wait_and_ingest.sh
set -u
cd "$(dirname "$0")/.." || exit 1
PY=/d/ailegend/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8

echo "[wait] $(date '+%H:%M:%S') 开始等 GitHub 配额"
for i in $(seq 1 60); do
  left=$(curl -s https://api.github.com/rate_limit | "$PY" -c "import sys,json;print(json.load(sys.stdin)['resources']['core']['remaining'])" 2>/dev/null || echo 0)
  reset=$(curl -s https://api.github.com/rate_limit | "$PY" -c "import sys,json,time;print(time.strftime('%H:%M:%S',time.localtime(json.load(sys.stdin)['resources']['core']['reset'])))" 2>/dev/null || echo '?')
  echo "[wait] $(date '+%H:%M:%S') 剩余 $left 次，重置于 $reset"
  if [ "${left:-0}" -gt 3 ] 2>/dev/null; then
    echo "[wait] 配额已恢复（剩余 $left）"
    break
  fi
  sleep 90
done

echo "[ingest] $(date '+%H:%M:%S') 开始全量导入"
"$PY" -X utf8 ingest_scale.py
echo "[ingest] 退出码 $?  $(date '+%H:%M:%S')"
