#!/usr/bin/env bash
# 在做好的镜像里检查一遍，不联网、没有显卡：环境对不对，两种训练的启动脚本是不是真的不用再装东西，RL 代码的测试过不过。
# 打包时自动运行；自己运行：docker run --rm --network none -v "$PWD/tests:/tests:ro" <镜像> bash /tests/in_image.sh
set -euo pipefail
pass() { echo "通过  $*"; }
fail() { echo "没过  $*"; exit 1; }

train-check --env
pass '两套环境的版本、加载、编译器'
one=$(du -sm /opt/venvs/grpo | cut -f1) both=$(du -smc /opt/venvs/grpo /opt/venvs/judge-sft | tail -1 | cut -f1)
echo "      一套 $one MB，两套一起 $both MB"
(( both < one * 13 / 10 )) || fail '两套环境没有共用文件，镜像会大一倍'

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

# 从这里起装作有一块 A100
cat > /usr/local/bin/nvidia-smi <<'X'
#!/usr/bin/env bash
case "$*" in
  *driver_version*) echo 'NVIDIA A100-SXM4-80GB, 81920 MiB, 580.00' ;;
  *memory.total*nounits*) echo 'NVIDIA A100-SXM4-80GB, 81920' ;;
  *memory.total*) echo 'NVIDIA A100-SXM4-80GB, 81920 MiB' ;;
  *memory.used*) echo 0 ;;
esac
X
chmod +x /usr/local/bin/nvidia-smi
mkdir -p /tmp/models/Qwen3.8-27B && touch /tmp/models/Qwen3.8-27B/.complete
said=$(bash /notebooks/judge_data/setup_sft.sh) || { echo "$said"; fail '裁判 SFT 的准备脚本'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == *'all there already'*ready ]] || fail '裁判 SFT 的准备脚本想再装东西'
pass '裁判 SFT：准备脚本断网也能走完'
said=$(cd /notebooks/rl/meeting && bash -euo pipefail -c 'source ./start_common.sh; need_a100; python_environment; echo "$(command -v python) $(python -c "import torch, fla, causal_conv1d; print(torch.__version__)")"') || { echo "$said"; fail 'GRPO 的准备脚本'; }
echo "$said" | sed 's/^/      /'
[[ "$said" == */opt/venvs/grpo/bin/python\ 2.10.0* ]] || fail 'GRPO 用的不是镜像里的环境'
pass 'GRPO：准备脚本断网也能走完'
rm /usr/local/bin/nvidia-smi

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
