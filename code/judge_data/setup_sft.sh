#!/usr/bin/env bash
# Environment and base model for the judge SFT, both on the machine's temporary disk (/tmp): nothing lands in the paid
# /storage. Run again after every machine start; what is there already is skipped. Starts no training.
set -euo pipefail
stamp() { echo "[Setup] $(date '+%T') $*"; }
spec=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null) || spec=
[[ "$spec" =~ (A100|RTX\ PRO\ 6000).*,\ *([0-9]+)$ ]] && (( BASH_REMATCH[2] >= 80000 )) ||
  { echo "Stopped: this needs one A100 with 80 GB or one RTX PRO 6000 (on Paperspace: Free-A100-80G). Found: ${spec:-no card}" >&2; exit 3; }
V=/tmp/judge-sft
triton=3.6.0  # as in the run that reached step 281, on the A100
# A Blackwell card needs a newer one, see kernel_check.py. Not 3.9: vLLM, which runs the validations, cannot be compiled with that any more
[[ "$spec" != *'RTX PRO'* ]] || triton=3.8.0
# In the Docker image this environment is ready (/tmp/judge-sft is a link into the image), and after the first start of a machine it is, too: then nothing is
# installed and no network is needed.
if "$V/bin/python" - /notebooks/mixed_requirements.txt 2>/dev/null <<'P'
import sys
from importlib.metadata import version
want = dict(line.strip().split('==') for line in open(sys.argv[1]) if '==' in line)
want.update({'fla-core': '0.6.0', 'flash-linear-attention': '0.6.0', 'peft': '0.22.0', 'accelerate': '1.16.0', 'causal-conv1d': '1.7.0'})
del want['triton']  # see below
assert len(want) > 190 and all(version(name) == number for name, number in want.items())
P
then
  stamp 'python packages: all there already'
  source "$V/bin/activate"
else
  stamp 'python packages (the versions of the GRPO runs, plus peft)'
  [[ -x "$V/bin/python" ]] || python3 -m venv "$V"
  [[ -x "$V/bin/uv" ]] || "$V/bin/python" -m pip install -q uv
  source "$V/bin/activate"
  uv pip install -q -r /notebooks/mixed_requirements.txt
  uv pip install -q 'peft==0.22.0' 'accelerate==1.16.0' -c /notebooks/mixed_requirements.txt
  # flash-linear-attention 0.6.1 (the version of the GRPO runs) has a new backward kernel that reads outside its memory on the A100
  # with this model's 16 key and 48 value heads, under Triton 3.6.0 and 3.7.1 alike. 0.6.0 does not have that kernel; with Triton
  # 3.6.0 it was checked on the same A100 against exact arithmetic (its issue 1598). train_judge_sft.py checks it again at every
  # start. Only this environment differs; the one of the GRPO runs stays as it is.
  uv pip install -q --no-deps 'fla-core==0.6.0' 'flash-linear-attention==0.6.0'
  if ! python -c 'import torch,causal_conv1d' 2>/dev/null; then
    stamp 'causal-conv1d'
    MAX_JOBS=8 TORCH_CUDA_ARCH_LIST='8.0;12.0' python -m pip install -q --no-build-isolation --no-deps causal-conv1d==1.7.0
  fi
fi
# INSTALLER is the file that is written last: where it is missing, an installation was interrupted
if ! python -c 'import sys; from importlib.metadata import distribution; d = distribution("triton"); assert d.version == sys.argv[1] and d.read_text("INSTALLER")' "$triton" 2>/dev/null; then
  stamp "triton $triton for this card"
  wheel=$(compgen -G "/opt/blackwell/*/triton-$triton-*.whl") || wheel="triton==$triton"  # the Docker image has it on its disk
  rm -rf "$V"/lib/python3*/site-packages/{triton,triton-*.dist-info}  # uv would leave a part of the old one behind when it is interrupted at that
  uv pip install -q --no-deps "$wheel"
fi
python - <<'P'
import importlib.metadata as m
print('[Setup]', ', '.join(f'{n} {m.version(n)}' for n in ('torch','triton','transformers','peft','accelerate','flash-linear-attention','causal-conv1d','vllm')))
P
stamp 'base model Qwen/Qwen3.8-27B (55.6 GB, official repository, fixed version)'
M=/tmp/models/Qwen3.8-27B
if [[ ! -f "$M/.complete" ]]; then
  hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir "$M" > /tmp/hf_download.log 2>&1 || { tail -5 /tmp/hf_download.log; exit 1; }
  python - "$M" <<'P'
import json, sys, pathlib
m = pathlib.Path(sys.argv[1]); index = json.loads((m / 'model.safetensors.index.json').read_text())
files = sorted(set(index['weight_map'].values())); size = sum((m / f).stat().st_size for f in files)
assert size == 55563006776, size
print(f'[Setup] {len(files)} weight files, {size/1e9:.1f} GB, size as published'); (m / '.complete').write_text('ok')
P
fi
stamp 'ready'
