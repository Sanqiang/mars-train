#!/usr/bin/env bash
# 照 clore.ai 的做法开几次机。它在机主那边运行的程序是公开的（https://gitlab.com/cloreai-public/hosting-agent 里的 lib/docker_cli_wrapper.py），这里用一样的参数：
# 直接运行镜像自己的启动脚本，公钥、口令和 Jupyter 的口令放在环境变量里。唯一的例外是“自动装 SSH”：那时换成它的启动脚本，再运行 /root/onstart.sh。
# 用法：bash tests/like_clore.sh <镜像>，在有 Docker 的机器上运行。
set -euo pipefail
image=$1 name=clore-order-123 work=$(mktemp -d)
fail() { echo "没过  $*"; docker logs --tail 30 $name 2>&1 || true; docker exec $name tail -20 /tmp/jupyter.log 2>&1 || true; docker rm -f $name > /dev/null 2>&1 || true; exit 1; }
start() {
  docker rm -f $name > /dev/null 2>&1 || true
  docker run --detach --tty --name $name --hostname O-123 --log-opt max-size=5m --log-opt max-file=1 --log-driver json-file --shm-size 1000m "$@" > /dev/null
}
find_it() { address=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' $name); }
jupyter() { curl -s -o /dev/null -w '%{http_code}' "http://$address:8888/api/status$1"; }
wait_for_jupyter() {
  for _ in $(seq 90); do [[ "$(jupyter '?token=made-up-token')" == 200 ]] && break; sleep 1; done
  [[ "$(jupyter '?token=made-up-token') $(jupyter '')" == '200 403' ]] || fail "Jupyter 进不去，或者没有口令也能进（$1）"
}
host_key() { ssh-keyscan -t ed25519 "$address" 2> /dev/null | awk '$2 == "ssh-ed25519" {print $3}'; }  # 从外面看，和用户的电脑看到的一样
enter() { ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 "$@"; }
[[ "$(docker run --rm --entrypoint ls "$image" /etc/ssh)" != *ssh_host* ]] || fail '镜像里带着 SSH 的主机密钥：它是公开的，谁都能拿到'

ssh-keygen -q -t ed25519 -N '' -f "$work/key"
start -e "SSH_KEY=$(cat "$work/key.pub")" -e JUPYTER_TOKEN=made-up-token -e WANDB_API_KEY=made-up --stop-timeout 0 "$image"
find_it; wait_for_jupyter '第一次开机'
said=$(enter -tt -i "$work/key" "root@$address" \
  "bash -ic 'echo key=\$WANDB_API_KEY; ls /notebooks/judge_data/start_sft.sh /notebooks/rl/meeting/run_rl.sh; train-check --env'" 2>&1) || { echo "$said"; fail 'SSH 用公钥进不去，或者进去以后检查没过'; }
[[ "$said" == *key=made-up* && "$said" == *start_sft.sh* && $(grep -c '结论：没问题' <<< "$said") == 2 ]] || { echo "$said"; fail 'SSH 进去以后少了密钥、代码或环境'; }
echo '通过  给了公钥和口令：SSH 和 JupyterLab 自己开好，密钥、代码和两套训练环境都在'
# 它把 8888 端口接到一个 https 网址上：网页的来源是那个网址，终端和 notebook 走的 WebSocket 也要能通
terminal=$(curl -s -X POST -H 'Authorization: token made-up-token' "http://$address:8888/api/terminals" | jq -r .name)
answer=$(curl -s -i -N -m 5 -H 'Host: x1.clorecloud.net' -H 'Origin: https://x1.clorecloud.net' -H 'Connection: Upgrade' -H 'Upgrade: websocket' -H 'Sec-WebSocket-Version: 13' \
  -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' "http://$address:8888/terminals/websocket/$terminal?token=made-up-token" 2> /dev/null | head -1 | tr -d '\r') || true
[[ "$answer" == *' 101 '* ]] || fail "从 https 网址打不开终端：$answer"
echo '通过  经过它的 https 网址，终端也能用'
first=$(host_key); [[ "$first" == AAAA* ]] || fail "看不到主机密钥：$first"
docker restart $name > /dev/null; find_it; wait_for_jupyter '重新启动以后'
enter -i "$work/key" "root@$address" true || fail '重新启动以后 SSH 进不去'
again=$(host_key); [[ "$again" == "$first" ]] || fail "重新启动以后主机密钥变了：$again"
echo '通过  重新启动以后都还能进'

start -e SSH_PASSWORD=made-up-password --stop-timeout 0 "$image"
find_it; printf '#!/bin/sh\necho made-up-password\n' > "$work/answer"; chmod +x "$work/answer"
for _ in $(seq 30); do said=$(SSH_ASKPASS="$work/answer" SSH_ASKPASS_REQUIRE=force enter -o PubkeyAuthentication=no "root@$address" hostname 2>&1) && break; sleep 1; done
[[ "$said" == O-123 ]] || { echo "$said"; fail 'SSH 用口令进不去'; }
other=$(host_key); [[ "$other" == AAAA* && "$other" != "$first" ]] || fail "两台机器的主机密钥一样，或者看不到：$other"
[[ "$(jupyter '')" == 000 ]] || fail '没给 Jupyter 的口令，它却开着'
echo '通过  只给 SSH 口令：能进，主机密钥每台不同，Jupyter 不开'

# 它的启动脚本没有公开。它说会装 SSH，再运行 /root/onstart.sh，每次开机都运行；这里还多运行两次，并且一次什么变量都不给
printf '#!/bin/sh\napt-get update -q && apt-get install -yq openssh-server && mkdir -p /run/sshd && /usr/sbin/sshd\nenv -i /root/onstart.sh\n/root/onstart.sh\n/root/onstart.sh\nexec sleep infinity\n' > "$work/entry"
chmod 755 "$work" "$work/entry"
start -e JUPYTER_TOKEN=made-up-token --mount "type=bind,src=$work/entry,dst=/etc/order_entrypoint.sh,readonly" --entrypoint /etc/order_entrypoint.sh --stop-timeout 0 "$image"
find_it; wait_for_jupyter '自动装 SSH'
sleep 8; [[ "$(docker top $name | grep -c 'bin/jupyter-lab')" == 1 ]] || { docker top $name; fail 'JupyterLab 开了不止一个'; }
echo '通过  打开“自动装 SSH”时，JupyterLab 也会开'
docker rm -f $name > /dev/null
