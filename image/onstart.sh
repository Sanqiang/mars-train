#!/bin/bash
# 放在 /root/onstart.sh。clore.ai 的“SSH auto-install entrypoint”会换掉镜像自己的启动脚本，由它装好 SSH，再运行这个文件：在这里把 JupyterLab 也开起来。
# vast.ai 也用这个位置，但它自己会开 Jupyter，所以那里什么都不做。
if [[ ! -f /.launch ]]; then
  export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
  [[ -n "${JUPYTER_TOKEN:-}" ]] || export JUPYTER_TOKEN="$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^JUPYTER_TOKEN=//p' | head -1)"  # 口令可能只有 1 号进程有
  env -u SSH_KEY -u SSH_PASSWORD train-entrypoint --services
fi
