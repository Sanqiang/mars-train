#!/usr/bin/env bash
# 装作 vast.ai：它在镜像上面再装一层（SSH 服务和 Jupyter），然后不用镜像自己的 ENTRYPOINT，直接启动这两样。
# 看看这样开机以后，SSH 和 Jupyter 能不能进，训练环境有没有被动过。它真正的启动脚本没有公开，这里照文档和它公开的代码写。
# 用法：bash tests/like_vast.sh <镜像>，在有 Docker 的机器上运行。
set -euo pipefail
fail() { echo "没过  $*"; docker logs --tail 30 like-vast 2>&1 || true; docker rm -f like-vast > /dev/null 2>&1 || true; exit 1; }
work=$(mktemp -d)
docker build -q -t like-vast - > /dev/null <<X
FROM $1
RUN false; true
RUN apt-get update -q && apt-get install -yq --no-install-recommends openssh-server sudo tmux \
 && pip install jupyter tornado notebook jupyterlab bash_kernel ipython ipywidgets jupyter_http_over_ws widgetsnbextension
X
docker rm -f like-vast > /dev/null 2>&1 || true
docker run -d --name like-vast -e JUPYTER_TOKEN=made-up-token -e WANDB_API_KEY=made-up --entrypoint bash like-vast -c '
  mkdir -p /run/sshd /root/.ssh && /usr/sbin/sshd
  openssl req -x509 -newkey rsa:2048 -nodes -subj /CN=test -days 2 -keyout /etc/instance.key -out /etc/instance.crt 2> /dev/null
  exec jupyter notebook --allow-root --ip=0.0.0.0 --port=8080 --no-browser --certfile=/etc/instance.crt --keyfile=/etc/instance.key --ServerApp.root_dir=/' > /dev/null
ssh-keygen -q -t ed25519 -N '' -f "$work/key"
docker exec -i like-vast bash -c 'mkdir -p /root/.ssh; cat > /root/.ssh/authorized_keys; chmod 600 /root/.ssh/authorized_keys' < "$work/key.pub"
address=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' like-vast)
for _ in $(seq 60); do code=$(curl -sk -o /dev/null -w '%{http_code}' "https://$address:8080/api/status?token=made-up-token") && [[ $code == 200 ]] && break; sleep 1; done
[[ "${code:-}" == 200 ]] || fail "Jupyter 进不去（$code）"
echo '通过  Jupyter 能进'
said=$(ssh -tt -i "$work/key" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "root@$address" \
  "bash -ic 'echo key=\$WANDB_API_KEY; ls /notebooks/judge_data/start_sft.sh /notebooks/rl/meeting/run_rl.sh; train-check --env'" 2>&1) || { echo "$said"; fail 'SSH 进不去，或者进去以后检查没过'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == *key=made-up* && "$said" == *start_sft.sh* && $(grep -c '结论：没问题' <<< "$said") == 2 ]] || fail 'SSH 进去以后少了密钥、代码或环境'
echo '通过  SSH 能进，密钥、代码和两套训练环境都在'
said=$(docker exec like-vast env -i HOME=/root TERM=xterm-256color /bin/bash -lic 'echo key=$WANDB_API_KEY; command -v train-check' 2> /dev/null) || true
[[ "$said" == *key=made-up*train-check* ]] || { echo "$said"; fail '什么变量都没有的终端里，没有密钥或命令'; }
# vast.ai 的 SSH 一登录就进 tmux
said=$(env -u LANG -u LC_ALL ssh -tt -i "$work/key" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "root@$address" \
  "TERM=xterm-256color tmux new-session 'bash -ic \"echo 中文 key=\\\$WANDB_API_KEY; sleep 2\"'" 2>&1) || true
[[ "$said" == *'中文 key=made-up'* ]] || { cat -v <<< "$said" | head -20; fail 'tmux 里中文不对，或者没有密钥'; }
echo '通过  什么变量都没有的终端里、tmux 里，都有密钥，中文也对'
docker rm -f like-vast > /dev/null
