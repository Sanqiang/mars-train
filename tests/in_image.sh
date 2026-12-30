#!/usr/bin/env bash
# 在做好的镜像里检查一遍，不联网、没有显卡：环境对不对，两种训练的启动脚本是不是真的不用再装东西，RL 代码的测试过不过。
# 打包时自动运行；自己运行：docker run --rm --network none -e HF_TOKEN=made-up-for-the-test -v "$PWD/tests:/tests:ro" <镜像> bash /tests/in_image.sh
set -euo pipefail
pass() { echo "通过  $*"; }
fail() { echo "没过  $*"; exit 1; }

train-check --env
pass '两套环境的版本、加载、编译器'
one=$(du -sm /opt/venvs/grpo | cut -f1) both=$(du -smc /opt/venvs/grpo /opt/venvs/judge-sft | tail -1 | cut -f1)
echo "      一套 $one MB，两套一起 $both MB"
(( both < one * 13 / 10 )) || fail '两套环境没有共用文件，镜像会大一倍'

for env in grpo judge-sft; do /opt/venvs/$env/bin/python -B /tests/gpu_code.py || fail "$env 里编译好的程序少了一种显卡的代码"; done
pass '编译好的显卡程序，A100 和 RTX PRO 6000 都能用'

[[ -x /tmp/mixed-grpo/bin/uv && -x /tmp/judge-sft/bin/uv && -f /notebooks/judge_data/start_sft.sh && -f /notebooks/rl/meeting/run_rl.sh ]] || fail '路径或代码没放好'
echo mine > /notebooks/judge_data/run_sft.sh
rm -rf /notebooks/rl /tmp/judge-sft
train-prepare
[[ $(cat /notebooks/judge_data/run_sft.sh) == mine ]] || fail '改过的文件被盖掉了'
[[ -f /notebooks/rl/meeting/run_rl.sh && -x /tmp/judge-sft/bin/python ]] || fail '缺的东西没有补上'
cp /opt/code/judge_data/run_sft.sh /notebooks/judge_data/
[[ -z "$(train-prepare)" ]] || fail '什么都不缺，却还在动'
rm -rf /notebooks/judge_data
[[ "$(bash -ic 'echo; ls /notebooks/judge_data' 2>/dev/null)" == *start_sft.sh* ]] || fail '新开的终端没有放好代码'
pass '路径和代码：缺的会补上，改过的不动，新终端里也一样'
[[ "$(env -u HF_TOKEN bash -ic 'echo "=$HF_TOKEN="' 2>/dev/null)" == *=made-up-for-the-test=* ]] || fail '启动时给的密钥，新终端里看不到'
[[ "$(HF_TOKEN=mine bash -ic 'echo "=$HF_TOKEN="' 2>/dev/null)" == *=mine=* ]] || fail '终端里已经有的密钥被换掉了'
[[ "$(env -i HOME=/root TERM=xterm bash -lic 'echo "=$HF_TOKEN=$LANG="' 2>/dev/null)" == *=made-up-for-the-test=C.UTF-8=* ]] || fail 'Jupyter 开的终端（登录 shell）里没有密钥'
pass '密钥：启动容器时给的，新终端里也有'
[[ "$(train-data < /dev/null 2>&1)" == *'缺少 B2_BUCKET'* ]] || fail 'train-data 这个命令起不来'
/opt/venvs/grpo/bin/python -B /tests/train_data_check.py > /tmp/data.log 2>&1 || { tail -20 /tmp/data.log; fail 'train-data'; }
pass "$(tail -1 /tmp/data.log)"
mkdir -p /tmp/p/checkpoints/run/step_20 /tmp/p/checkpoints/run/step_40; echo '{"20": 0.8, "40": 0.7}' > /tmp/p/checkpoints/run/rewards.json
for step in 20 40; do for file in config.json model.safetensors trainer_state.pt; do echo $step > /tmp/p/checkpoints/run/step_$step/$file; done; done
RL_STORAGE=/tmp/p train-pack run > /dev/null && [[ "$(tar tf /tmp/p/run-step_20.tar | sort | tr '\n' ' ')" == 'run-step_20/ run-step_20/config.json run-step_20/model.safetensors ' ]] || fail 'train-pack'
pass 'train-pack：分数最高的一步打成一个文件'

# 从这里起装作有显卡，先是一块 A100
cat > /usr/local/bin/nvidia-smi <<'X'
#!/usr/bin/env bash
card='NVIDIA A100-SXM4-80GB' size=81920
case "$*" in
  *query-gpu=name\ *) echo "$card" ;;
  -L) echo "GPU 0: $card (UUID: GPU-made-up)" ;;
  *driver_version*) echo "0, $card, $size MiB, 4 MiB, 580.00" ;;
  *memory.total*nounits*) echo "$card, $size" ;;
  *utilization.gpu*) echo "$card, 0 %, 4 MiB" ;;
  *memory.used*) echo 0 ;;
esac
X
chmod +x /usr/local/bin/nvidia-smi
show() { sed -i "s/^card=.*/card='NVIDIA $1' size=$2/" /usr/local/bin/nvidia-smi; }  # 换一种显卡
triton() { for env in grpo judge-sft; do echo "$env $(ls -d "${1:-/opt/venvs}"/$env/lib/python3.11/site-packages/triton-*.dist-info | sed 's/.*triton-//; s/.dist-info//' | tr '\n' ' ')"; done | xargs; }
[[ -z "$(train-prepare)" && "$(triton)" == 'grpo 3.6.0 judge-sft 3.6.0' && "$(cat /opt/venvs/.card)" == *A100* ]] || fail 'A100 上应该什么都不换'
mkdir -p /tmp/models/Qwen3.8-27B && touch /tmp/models/Qwen3.8-27B/.complete
said=$(bash /notebooks/judge_data/setup_sft.sh) || { echo "$said"; fail '裁判 SFT 的准备脚本'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == *'all there already'*ready ]] || fail '裁判 SFT 的准备脚本想再装东西'
pass '裁判 SFT：准备脚本断网也能走完'
said=$(cd /notebooks/rl/meeting && bash -euo pipefail -c 'source ./start_common.sh; need_card; python_environment; echo "$(command -v python) $(python -c "import torch, fla, causal_conv1d; print(torch.__version__)")"') || { echo "$said"; fail 'GRPO 的准备脚本'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == */opt/venvs/grpo/bin/python\ 2.10.0* ]] || fail 'GRPO 用的不是镜像里的环境'
pass 'GRPO：准备脚本断网也能走完'

# 换成 RTX PRO 6000：要换上更新的 Triton。开机时会自动换，先在两套空的环境上试；启动脚本自己也会换，在真的环境上试
show 'RTX PRO 6000 Blackwell Server Edition' 97887
for env in grpo judge-sft; do uv venv -q --offline --python /usr/local/bin/python3 /tmp/v/$env; done
said=$(TRAIN_VENVS=/tmp/v train-prepare -q 2>&1); echo "$said" | sed 's/^/      /'
[[ $(wc -l <<< "$said") == 2 && "$(triton /tmp/v)" == 'grpo 3.9.0 judge-sft 3.8.0' && -z "$(TRAIN_VENVS=/tmp/v train-prepare)" ]] || fail "开机时没有换好 Triton：$(triton /tmp/v)"
# 换到一半被打断的样子：新的缺文件，旧的还剩一个空文件夹
broken() { rm -rf "$1"/triton/runtime "$1"/triton-*.dist-info/{INSTALLER,direct_url.json,uv_cache.json}; mkdir "$1"/triton-3.6.0.dist-info; }
site=lib/python3.11/site-packages
broken /tmp/v/grpo/$site; rm /tmp/v/.card
said=$(TRAIN_VENVS=/tmp/v train-prepare -q 2>&1)
[[ $(wc -l <<< "$said") == 1 && -d /tmp/v/grpo/$site/triton/runtime && "$(triton /tmp/v)" == 'grpo 3.9.0 judge-sft 3.8.0' && -e /tmp/v/.card ]] ||
  { echo "$said"; fail "换到一半被打断，下次开机没有修好：$(triton /tmp/v)"; }
rm -r /tmp/v /opt/venvs/.card
began=$SECONDS
said=$(bash /notebooks/judge_data/setup_sft.sh 2>&1; cd /notebooks/rl/meeting; bash -euo pipefail -c 'source ./start_common.sh; need_card; python_environment' 2>&1) || { echo "$said"; fail '启动脚本没能换上更新的 Triton'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == *'all there already'*ready* && "$(triton)" == 'grpo 3.9.0 judge-sft 3.8.0' ]] || fail "启动脚本没有换好 Triton：$(triton)"
[[ -z "$(train-prepare 2>&1)" && "$(cat /opt/venvs/.card)" == *'RTX PRO 6000'* ]] || fail '已经换好了，还想再换'
broken /opt/venvs/grpo/$site; broken /opt/venvs/judge-sft/$site
said=$(bash /notebooks/judge_data/setup_sft.sh 2>&1; cd /notebooks/rl/meeting; bash -euo pipefail -c 'source ./start_common.sh; need_card; python_environment' 2>&1) &&
  [[ -d /opt/venvs/grpo/$site/triton/runtime && -d /opt/venvs/judge-sft/$site/triton/runtime && "$(triton)" == 'grpo 3.9.0 judge-sft 3.8.0' ]] ||
  { echo "$said"; fail "换到一半被打断，启动脚本没有修好：$(triton)"; }
cp -r /notebooks/rl /tmp/rl.new; grep -rl blackwell /notebooks/rl | xargs sed -i 's/blackwell/old/g'
[[ "$(train-prepare -q 2>&1)" == *旧镜像留下的代码* ]] || fail '旧镜像留下的代码，没有提醒'
kept=$(cat /opt/venvs/.card); echo 'NVIDIA RTX A4000' > /opt/venvs/.card  # 开机时看的是另一块卡，RTX PRO 6000 是第二块
[[ "$(train-prepare -q 2>&1)" == *旧镜像留下的代码* ]] || fail 'RTX PRO 6000 是第二块卡时，没有提醒'
echo "$kept" > /opt/venvs/.card
rm -r /notebooks/rl; mv /tmp/rl.new /notebooks/rl
[[ -z "$(train-prepare 2>&1)" ]] || fail '代码是新的，却还在提醒'
pass "RTX PRO 6000：断网也能换上更新的 Triton（$((SECONDS - began)) 秒）"
# 没有显卡也能让 Triton 为它编译：看看换上的版本能不能编译每个计算核心，这块显卡放不放得下
began=$SECONDS jobs=
for what in grpo judge-sft vllm; do
  /opt/venvs/${what/vllm/judge-sft}/bin/python -B /tests/compile_kernels.py $what > /tmp/compile-$what.log 2>&1 & jobs+=" $!:$what"
done
for job in $jobs; do
  wait ${job%:*} || { tail -40 /tmp/compile-${job#*:}.log; fail "为 RTX PRO 6000 编译计算核心：${job#*:}"; }
  tail -1 /tmp/compile-${job#*:}.log | sed 's/^/      /'
done
pass "训练和验证用到的计算核心，都能为 RTX PRO 6000 编译（$((SECONDS - began)) 秒）"

accepts() { (cd /notebooks/rl/meeting && bash -euo pipefail -c 'source ./start_common.sh; need_card') > /dev/null 2>&1 && bash /notebooks/judge_data/setup_sft.sh > /dev/null 2>&1; }
for card in 'RTX PRO 6000 Blackwell Workstation Edition:97887' 'RTX PRO 6000 Blackwell Server Edition:97887' 'RTX PRO 6000 Blackwell Max-Q Workstation Edition:97887'; do
  show "${card%:*}" "${card#*:}"
  accepts || fail "不认这种显卡：$card"
done
pass '几种 RTX PRO 6000 都认'
show A100-PCIE-40GB 40960
! accepts || fail '40 GB 的 A100 也放行了'
show 'RTX PRO 6000 Blackwell Workstation Edition' 97887
# 看护脚本：失败两次以后不再自己启动；但那是上次开机时记的，就重新数
mkdir -p /tmp/w; echo '[job] 1 2 3 NEED_HUMAN x' > /tmp/w/sft.log; echo 2 > /tmp/w/tries; echo 'echo started' > /tmp/w/start.sh
watch() { WATCH_DIR=/tmp/w WATCH_OUT=/tmp/w/out WATCH_TRIES=/tmp/w/tries WATCH_DRIVER='^nobody$' WATCH_START=/tmp/w/start.sh bash /notebooks/judge_data/watch_sft.sh | tail -1; }
[[ "$(watch)" == *NEED_HUMAN* ]] || fail '看护脚本：失败两次以后还在自己启动'
touch -d yesterday /tmp/w/tries
[[ "$(watch)" == *STARTED* && $(cat /tmp/w/tries) == 1 ]] || fail '看护脚本：重新开机以后没有重新数'
pass '看护脚本'
rm /usr/local/bin/nvidia-smi
said=$(train-check 2>&1) || { echo "$said"; fail 'train-check'; }
[[ "$said" == *没有找到显卡*内存*GB*'没有  RL 训练的会议数据（下载：train-data）'*'没有  WANDB_API_KEY'* ]] || { echo "$said"; fail 'train-check 说得不对'; }
pass 'train-check'

for command in "lab --ServerApp.trust_xheaders=True --ServerApp.disable_check_xsrf=False --ServerApp.allow_remote_access=True --ServerApp.allow_origin=* --ServerApp.allow_credentials=True" \
               "notebook --NotebookApp.trust_xheaders=True --NotebookApp.disable_check_xsrf=False --NotebookApp.allow_remote_access=True --NotebookApp.allow_origin=*"; do
  set -f; jupyter $command --allow-root --ip=0.0.0.0 --no-browser > /tmp/jupyter.log 2>&1 & set +f
  for _ in $(seq 60); do answer=$(curl -fs http://127.0.0.1:8888/api) && break; sleep 1; done
  kill $! 2>/dev/null || true; wait $! 2>/dev/null || true
  [[ "${answer:-}" == *version* ]] || { tail -20 /tmp/jupyter.log; fail "jupyter ${command%% *} 没有起来"; }
  pass "jupyter ${command%% *}：$answer"
  answer=
done

# RL 代码的测试。有两个要拿 v2r1 的训练程序和裁判的数据脚本来对照，按它们习惯的位置摆好
mkdir -p /tmp/t/baseline-mixed-v2r1 /tmp/t/裁判模型
cp -a /opt/code/rl /tmp/t/rl
cp /tests/v2r1_train_grpo_full.py /tmp/t/baseline-mixed-v2r1/train_grpo_full.py
cp /opt/code/judge_data/build_judge_data.py /tmp/t/裁判模型/
# vast.ai 的 Jupyter 方式：先用 PATH 里的第一个 pip 装一遍这些包（现在断网，真要装就会失败），再从 PATH 启动 jupyter，带口令和证书
[[ "$(command -v pip) $(command -v jupyter)" == '/opt/venvs/jupyter/bin/pip /opt/venvs/jupyter/bin/jupyter' ]] || fail 'PATH 里最前面的不是 Jupyter 那套环境'
said=$(pip install jupyter tornado notebook jupyterlab bash_kernel ipython ipywidgets jupyter_http_over_ws widgetsnbextension 2>&1) || { tail -5 <<< "$said"; fail 'vast.ai 开机时还得装东西'; }
[[ "$said" != *Installing* ]] || { echo "$said"; fail 'vast.ai 开机时还会装东西'; }
openssl req -x509 -newkey rsa:2048 -nodes -subj /CN=test -days 2 -keyout /tmp/key.pem -out /tmp/cert.pem 2> /dev/null
ask() { curl -sk -o /tmp/answer -w '%{http_code}' "$@"; }
for kind in notebook lab; do
  JUPYTER_TOKEN=made-up-token jupyter $kind --allow-root --ip=0.0.0.0 --port=8080 --no-browser --certfile=/tmp/cert.pem --keyfile=/tmp/key.pem > /tmp/jupyter.log 2>&1 &
  for _ in $(seq 60); do ask https://127.0.0.1:8080/api > /dev/null && break; sleep 1; done
  codes="$(ask https://127.0.0.1:8080/api/status) $(ask -H 'Authorization: token made-up-token' https://127.0.0.1:8080/api/status) $(ask -X POST -H 'Authorization: token made-up-token' https://127.0.0.1:8080/api/terminals)" || true
  terminal=$(cat /tmp/answer)
  kill $! 2>/dev/null || true; wait $! 2>/dev/null || true
  [[ "$codes $terminal" == '403 200 200 '*name* ]] || { echo "$codes $terminal"; tail -20 /tmp/jupyter.log; fail "jupyter $kind 带口令和证书"; }
  pass "jupyter $kind 带证书：没有口令进不去，有口令能进，能开终端"
done
JUPYTER_TOKEN= JUPYTER_PORT=9999 train-jupyter > /tmp/jupyter.log 2>&1 &
for _ in $(seq 60); do ask http://127.0.0.1:9999/api > /dev/null && break; sleep 1; done
token=$(grep -m 1 -oE 'token=[0-9a-f]{40}' /tmp/jupyter.log) || { cat /tmp/jupyter.log; fail 'train-jupyter 没有给出口令'; }
codes="$(ask http://127.0.0.1:9999/api/status) $(ask "http://127.0.0.1:9999/api/status?$token")" || true
kill $! 2>/dev/null || true; wait $! 2>/dev/null || true
[[ "$codes" == '403 200' ]] || { echo "$codes"; tail -20 /tmp/jupyter.log; fail 'train-jupyter'; }
pass 'train-jupyter：自己开 JupyterLab，随机口令'
/opt/venvs/jupyter/bin/python - <<'X' || fail '在 notebook 里用训练环境'
import nbclient, nbformat
import os
os.environ.pop('HF_TOKEN')  # Jupyter 不一定有启动容器时给的密钥，内核要自己去拿
line = "import torch, sys, os; from importlib.metadata import version; print(torch.__version__, version('fla-core'), sys.prefix, os.getenv('HF_TOKEN'))"
for kernel, want in (('grpo', '2.10.0+cu128 0.6.1 /opt/venvs/grpo made-up-for-the-test'), ('judge-sft', '2.10.0+cu128 0.6.0 /opt/venvs/judge-sft made-up-for-the-test'), ('python3', None)):
    cells = [line, f'!python -c "{line}"'] if want else ['print(1 + 1)']
    book = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    nbclient.NotebookClient(book, kernel_name=kernel, timeout=180).execute()
    for cell in book.cells:
        text = ''.join(o.get('text', '') for o in cell.outputs if o.get('name') == 'stdout').strip()
        print('      notebook 内核', kernel, '->', text)
        assert text == (want or '2'), text
X
pass '在 notebook 里能用两套训练环境，包括 !python 和密钥'
train-check --env > /tmp/check.log || { cat /tmp/check.log; fail '装完 Jupyter 以后训练环境变了'; }
pass '训练环境没有被动过'
cd /tmp/t/rl
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
bad=0
for test in tests/test_*.py; do  # 全部跑完再说，一次就能看到所有问题
  began=$SECONDS
  if /opt/venvs/grpo/bin/python "$test" > /tmp/test.log 2>&1 && ! grep -q '^FAIL' /tmp/test.log; then pass "$test（$((SECONDS - began)) 秒）"
  else bad=1; echo "没过  $test"; grep '^FAIL' /tmp/test.log | cut -c1-300 | head -30; tail -8 /tmp/test.log | cut -c1-300; fi
done
began=$SECONDS
/opt/venvs/grpo/bin/python tests/rehearse_online.py --learn grpo > /tmp/test.log 2>&1 || { tail -40 /tmp/test.log; fail '用很小的假模型从头训练一遍'; }
tail -3 /tmp/test.log | cut -c1-200 | sed 's/^/      /'
grep -qE '^grpo +[0-9.]+ -> [0-9.]+ ' /tmp/test.log || { tail -40 /tmp/test.log; fail '用很小的假模型从头训练一遍'; }  # 练坏了它也不报错，要看有没有这一行成绩
pass "train_rl.py 用很小的假模型从头训练一遍（$((SECONDS - began)) 秒）"
(( bad == 0 )) || fail '有测试没过，见上'
echo '全部通过'
