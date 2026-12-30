# What run_rl.sh, run_offline.sh and run_distill.sh have in common. They read this file with "source": the machine, the keys, the Python environment,
# the student and the key facts.
export RL_STORAGE="${RL_STORAGE:-/storage}"  # the disk that survives a stop of the machine
stamp() { echo "[Start] $(date '+%T') $*"; }

# The card: an A100 with 80 GB or an RTX PRO 6000 (Blackwell, 96 GB). A run uses one: the first, or the one CUDA_VISIBLE_DEVICES names, as in
#   CUDA_VISIBLE_DEVICES=1 bash run_rl.sh gspo
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
card() { nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu="$1" --format=csv,noheader,nounits 2>/dev/null || true; }

need_card() {
  local spec used
  spec=$(card name,memory.total)
  if ! [[ "$spec" != *$'\n'* && "$spec" =~ ^NVIDIA\ (A100|RTX\ PRO\ 6000).*,\ *([0-9]+)$ ]] || (( BASH_REMATCH[2] < 80000 )); then
    echo "Stopped. This needs one A100 with 80 GB or one RTX PRO 6000 (on Paperspace: Free-A100-80G). Found: ${spec:-no card}" >&2
    exit 3
  fi
  used=$(card memory.used)
  if [[ "$used" =~ ^[0-9]+$ ]] && (( used > 1000 )); then
    echo "Stopped. Another program holds $used MiB of the GPU: a training, or a notebook that is still open (Kernel > Shut Down Kernel)." >&2
    exit 3
  fi
}

# The keys come first, because everything after them takes some minutes: from the environment, from where the finished runs took them, or typed in
# without being shown. They stay in this shell until hand_over_keys gives them to the trainer.
judge_key() {
  if [[ -z "${OPENAI_API_KEY:-}" && -r /notebooks/.mixed-private/openai_api_key ]]; then
    OPENAI_API_KEY=$(head -n 1 /notebooks/.mixed-private/openai_api_key)
  fi
  if [[ -z "${OPENAI_API_KEY:-}" && -t 0 ]]; then
    read -rs -p 'OpenAI API key for the judge (hidden, this run only): ' OPENAI_API_KEY
    echo
  fi
  [[ -n "${OPENAI_API_KEY:-}" ]] || { echo 'Set OPENAI_API_KEY for the judge.' >&2; exit 2; }
}

wandb_key() {
  [[ "${USE_WANDB:-1}" == 1 ]] || return 0
  if [[ -z "${WANDB_API_KEY:-}" && -r /notebooks/setup_and_download.sh ]]; then
    eval "$(grep -E '^export WANDB_API_KEY=' /notebooks/setup_and_download.sh)"
  fi
  if [[ -z "${WANDB_API_KEY:-}" && -t 0 ]]; then
    read -rs -p 'W&B API key for the charts (hidden, this run only): ' WANDB_API_KEY
    echo
  fi
  [[ -n "${WANDB_API_KEY:-}" ]] || { echo 'Set WANDB_API_KEY, or USE_WANDB=0 for a run without charts.' >&2; exit 2; }
}

hand_over_keys() {
  [[ -z "${OPENAI_API_KEY:-}" ]] || export OPENAI_API_KEY
  [[ -z "${WANDB_API_KEY:-}" ]] || export WANDB_API_KEY
}

python_environment() {
  stamp 'python environment'
  local V=/tmp/mixed-grpo triton=3.6.0 wheel  # as in the finished runs, on the A100
  [[ "$(card name)" != *'RTX PRO'* ]] || triton=3.9.0  # 3.6.0 is too old for a Blackwell card, see kernel_check.py
  if [[ ! -x "$V/bin/uv" ]]; then
    python3 -m venv "$V"
    "$V/bin/python" -m pip install -q uv
  fi
  source "$V/bin/activate"
  if ! python -c 'from importlib.metadata import version; assert all(version(p)==v for p,v in [s.strip().split("==") for s in open("mixed_requirements.txt") if s.strip()] if p != "triton")' 2>/dev/null; then
    uv pip install -r mixed_requirements.txt
  fi
  # INSTALLER is the file that is written last: where it is missing, an installation was interrupted
  if ! python -c 'import sys; from importlib.metadata import distribution; d = distribution("triton"); assert d.version == sys.argv[1] and d.read_text("INSTALLER")' "$triton" 2>/dev/null; then
    wheel=$(compgen -G "/opt/blackwell/*/triton-$triton-*.whl") || wheel="triton==$triton"  # the Docker image has it on its disk
    rm -rf "$V"/lib/python3*/site-packages/{triton,triton-*.dist-info}  # uv would leave a part of the old one behind when it is interrupted at that
    uv pip install --no-deps "$wheel"
  fi
  if ! python -c 'import torch,causal_conv1d' 2>/dev/null; then
    MAX_JOBS=3 TORCH_CUDA_ARCH_LIST='8.0;12.0' python -m pip install --no-build-isolation --no-deps causal-conv1d==1.7.0
  fi
}

# right_kernels <folder of a model> <training|writing> ...: does this card compute the linear attention of the model right? Only asked on a Blackwell card,
# once per card and driver: there the programs are compiled by a Triton that the finished runs did not have.
right_kernels() {
  [[ "$(card name)" == *'RTX PRO'* ]] || return 0
  stamp "the linear attention of $(basename "$1") on this card (some minutes the first time)"
  python kernel_check.py "$@" --once < /dev/null && return
  [[ $? == 3 ]] || echo 'Stopped. The check of the linear attention did not finish, see above. Start again; if it happens again, take another machine.' >&2
  exit 3
}

# local_model <name on Hugging Face> [<fixed version>]: puts the folder of the model into LOCAL_MODEL. It is taken from the storage if it is there, else it
# is loaded into /tmp, which every stop of the machine empties. What is complete already is not loaded again.
local_model() {
  local name="${1#*/}"
  LOCAL_MODEL="$RL_STORAGE/models/$name"
  [[ ! -s "$LOCAL_MODEL/config.json" ]] || return 0
  LOCAL_MODEL="/tmp/mixed-models/$name"
  stamp "model $1"
  python -c 'import sys; from huggingface_hub import snapshot_download as get; get(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' "$1" "${2:-main}" "$LOCAL_MODEL"
}

student_model() {
  if [[ -z "${STUDENT_MODEL_PATH:-}" ]]; then
    local_model Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc
    STUDENT_MODEL_PATH="$LOCAL_MODEL"
  fi
  export STUDENT_MODEL_PATH
}

# After the last download: nothing is looked up on Hugging Face any more.
settings_for_the_trainer() {
  export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 USE_HUB_KERNELS=NO
  export GRPO_JUDGE_CONCURRENCY="${GRPO_JUDGE_CONCURRENCY:-64}" GRPO_VALIDATION_JUDGE_CONCURRENCY="${GRPO_VALIDATION_JUDGE_CONCURRENCY:-64}"
  export GRPO_LUNA_TIMEOUT="${GRPO_LUNA_TIMEOUT:-900}" GRPO_REWARD_RECALL="${GRPO_REWARD_RECALL:-0.5}"
  export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
  export TRITON_DEFAULT_FP_FUSION=1  # what it does anyway. Triton 3.9 warns when this is not said
}

# key_facts <run>: the key-fact lists of v2r1, copied once, so that every method is scored against the same lists and none changes another run's.
key_facts() {
  export MIXED_KEYFACTS_DIR="${MIXED_KEYFACTS_DIR:-$RL_STORAGE/keyfacts/$1}"
  [[ ! -d "$MIXED_KEYFACTS_DIR" ]] || return 0
  local shared="$RL_STORAGE/keyfacts/baseline-mixed-v2r1"
  [[ -d "$shared" ]] || shared="$RL_STORAGE/keyfacts"
  if ! compgen -G "$shared/*.jsonl" > /dev/null; then
    echo "Stopped. No key-fact lists in $shared. Recall is measured against them, and every method against those of v2r1." \
      'In the Docker image, train-data brings them back from B2.' >&2
    exit 4
  fi
  mkdir -p "$MIXED_KEYFACTS_DIR.part"
  cp "$shared"/*.jsonl "$MIXED_KEYFACTS_DIR.part/"
  mv "$MIXED_KEYFACTS_DIR.part" "$MIXED_KEYFACTS_DIR"
  echo "[KeyFacts] copied from $shared"
}
