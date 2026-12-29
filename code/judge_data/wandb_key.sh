#!/usr/bin/env bash
# For the user: paste the W&B key here. It is not shown. It goes into /notebooks/setup_and_download.sh, the only file the training
# reads it from, and nowhere else. If the training is running without W&B, everything so far is sent at once.
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" || exit 1
KEYS=${SFT_KEYS:-/notebooks/setup_and_download.sh} PY=${SFT_PYTHON:-/tmp/judge-sft/bin/python}
while :; do
  read -rsp '请粘贴 W&B 的密钥（粘贴后不会显示），然后按回车：' k || { echo; exit 1; }
  echo
  k=${k//[[:space:]]/}
  [[ "$k" =~ ^[A-Za-z0-9_-]{30,}$ ]] && break
  echo '这不像一个密钥，没有保存，请再粘贴一次。'
done
umask 077
{ grep -svE '^export WANDB_API_KEY=' "$KEYS"; printf 'export WANDB_API_KEY=%s\n' "$k"; } > "$KEYS.new" && mv "$KEYS.new" "$KEYS" || exit 1
echo '已保存。'
if [[ -x "$PY" ]] && grep -a '^\[W&B\]' sft.log 2>/dev/null | tail -1 | grep -q 'NOT connected'; then
  echo '正在连接 W&B，把已有的数据补传上去……'
  WANDB_API_KEY=$k timeout 300 "$PY" train_judge_sft.py --log 2>&1 | grep -a '^\[W&B\]' || echo '这次没连上，下一个任务开始时会再试。'
fi
