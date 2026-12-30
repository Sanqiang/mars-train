"""不用显卡：把线性注意力的每个 Triton 小程序，照 RTX PRO 6000（sm_120）真的编译一遍。用法（在对应的环境里）：compile_kernels.py grpo|judge-sft|vllm
Triton 是到了机器上才编译的，所以装好了包不等于能用：有的写法新版已经删掉，有的编译出来放不进这块显卡的共享内存。
每个小程序有几种配置，在显卡上会挨个试，挑最快的。这里也挨个编译，每个至少要有一种放得下。
只编译，不运行，所以看不出算得对不对。那要在机器上查：train-check，训练开始前也会自己查（kernel_check.py）。"""
import collections, os, sys, tempfile, time, types

what = sys.argv[1]
ARCH, SHARED = 120, 101376  # 显卡的型号，和每块程序最多能用的共享内存（字节）
os.environ.update(TRITON_CACHE_DIR=tempfile.mkdtemp(), TRITON_DEFAULT_FP_FUSION='1', USE_HUB_KERNELS='NO', HF_HUB_OFFLINE='1', VLLM_LOGGING_LEVEL='ERROR')
import torch, triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import CompiledKernel
from triton.runtime.driver import driver
from triton.runtime.errors import OutOfResources

sizes, failed = collections.defaultdict(list), collections.Counter()  # 每个小程序的各种配置要多少共享内存；没编译成的


def load(self):
    """代替 CompiledKernel._init_handles：不装到显卡上，只看放不放得下。"""
    if self._run is None:
        need = self.metadata.shared
        sizes[self.metadata.name].append(need)

        def run(*_):
            if need > SHARED:
                raise OutOfResources(need, SHARED, 'shared memory')
        self._run = run
    self._run()


def bench(call, quantiles=None):
    """代替计时：能编译、放得下，就算一样快。"""
    try:
        call()
    except Exception as exc:
        if not isinstance(exc, OutOfResources):
            failed[type(exc).__name__] += 1
        raise
    return [1.0, 1.0, 1.0]


# 装作有这块显卡。这几个库加载时就会来问，所以要先放好
CompiledKernel._init_handles = load
backends['nvidia'].driver.is_active = staticmethod(lambda: True)
driver.set_active(types.SimpleNamespace(
    get_current_target=lambda: GPUTarget('cuda', ARCH, 32), get_current_device=lambda: 0, get_current_stream=lambda device: None, get_benchmarker=lambda: bench,
    utils=types.SimpleNamespace(get_device_properties=lambda device: {'max_shared_mem': SHARED, 'multiprocessor_count': 188})))
torch.cuda.device_count, torch.cuda.current_device = lambda: 1, lambda: 0
torch.cuda.get_device_name = lambda *_: 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
torch.cuda.get_device_capability = lambda *_: divmod(ARCH, 10)
torch.cuda.get_device_properties = lambda *_: types.SimpleNamespace(shared_memory_per_block=49152, shared_memory_per_block_optin=SHARED, multi_processor_count=188)

DIM, KEYS = 128, 16
STUDENT, TEACHERS, JUDGE = 16, (32, 48), 48  # 几个 value 头：Qwen3.5-2B，它的老师 9B 和 27B（只写不练），裁判 Qwen3.8-27B


def numbers(rows, tokens, heads):
    make = lambda *shape: torch.randn(rows, tokens, *shape, dtype=torch.bfloat16)
    return dict(q=make(KEYS, DIM), k=make(KEYS, DIM), v=make(heads, DIM), g=-make(heads).float().abs(), beta=make(heads).sigmoid())


def training(heads):
    """transformers 里的模型训练时用的（flash-linear-attention），包括求梯度。"""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    inputs = {name: x.requires_grad_() for name, x in numbers(2, 300, heads).items()}
    chunk_gated_delta_rule(**inputs, use_qk_l2norm_in_kernel=True)[0].sum().backward()


@torch.no_grad()
def writing(heads):
    """写摘要时用的：读一段、接着读、一次写一个词。还有老师给摘要打分时用的：只读，不留状态。对 Triton 来说，要不要状态是不同的程序。"""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    state = torch.zeros(2, heads, DIM, DIM)
    for start, keep in (None, False), (None, True), (state, True):
        chunk_gated_delta_rule(**numbers(2, 300, heads), initial_state=start, output_final_state=keep, use_qk_l2norm_in_kernel=True)
    fused_recurrent_gated_delta_rule(**numbers(2, 1, heads), initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)


@torch.no_grad()
def validation():
    """vLLM 自己带的那一份，裁判验证时用（exam_judge.py）。照 gdn_linear_attn.py 的 _warmup_prefill_kernels 和 _forward_core 调用。"""
    from vllm.model_executor.layers.fla.ops import (chunk_gated_delta_rule, fused_recurrent_gated_delta_rule_packed_decode, fused_sigmoid_gating_delta_rule_update,
                                                    layernorm_guard)
    from vllm.model_executor.layers.mamba.gdn_linear_attn import fused_gdn_gating
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    layernorm_guard.num_compute_units = lambda *_: 188
    VALUES = JUDGE
    half = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16)
    index = lambda *values: torch.tensor(values, dtype=torch.int32)
    width = (2 * KEYS + VALUES) * DIM
    decay, bias, weight = torch.zeros(VALUES), half(VALUES), half(width, 4)
    for kind in torch.float32, torch.bfloat16:  # 状态用哪种精度存，由模型的设置决定
        states = lambda n: torch.zeros(n, VALUES, DIM, DIM, dtype=kind)
        for tokens in 16, 32, 64, 300:
            x = numbers(1, tokens, VALUES)
            x['g'], x['beta'] = fused_gdn_gating(decay, half(tokens, VALUES), half(tokens, VALUES), bias)
            chunk_gated_delta_rule(**x, initial_state=states(1), output_final_state=True, cu_seqlens=index(0, tokens), use_qk_l2norm_in_kernel=True)
        fused_recurrent_gated_delta_rule_packed_decode(half(8, width), half(8, VALUES), half(8, VALUES), decay, bias, DIM ** -0.5, states(8), half(8, 1, VALUES, DIM),
                                                       index(*range(8)), use_qk_l2norm_in_kernel=True)
        x = numbers(1, 8, VALUES)
        fused_sigmoid_gating_delta_rule_update(A_log=decay, a=half(8, VALUES), b=half(8, VALUES), dt_bias=bias, q=x['q'], k=x['k'], v=x['v'], initial_state=states(8),
                                               inplace_final_state=True, cu_seqlens=index(*range(9)), ssm_state_indices=index(*range(8)), use_qk_l2norm_in_kernel=True)
    memory = half(8, 3, width).transpose(1, 2)
    causal_conv1d_fn(half(300, width).transpose(0, 1), weight, None, conv_states=memory, query_start_loc=index(0, 100, 300), cache_indices=index(0, 1),
                     has_initial_state=torch.tensor([True, False]), activation='silu')
    causal_conv1d_update(half(8, width), memory, weight, None, 'silu', conv_state_indices=index(*range(8)), validate_data=True)
    layernorm_guard.rmsnorm_fn(half(300 * VALUES, DIM), half(DIM), None, z=half(300 * VALUES, DIM), eps=1e-6, norm_before_gate=True)


began = time.time()
if what == 'grpo':
    training(STUDENT)
    for heads in STUDENT, *TEACHERS:
        writing(heads)
elif what == 'judge-sft':
    training(JUDGE)
else:
    validation()
for name, needs in sorted(sizes.items()):
    fits = [n for n in needs if n <= SHARED]
    print(f'      {name}：{len(needs)} 种配置，放得下 {len(fits)} 种，最大的要 {max(needs) / 1024:.0f} KB')
print(f'      {what}：Triton {triton.__version__}，给 sm_{ARCH} 编译了 {len(sizes)} 个小程序、{sum(map(len, sizes.values()))} 种配置，{time.time() - began:.0f} 秒'
      + (f'。没编译成的：{dict(failed)}' if failed else ''))
