"""一套 Python 环境是不是和当初训练时一模一样，能不能加载，编译器能不能用；有显卡就再真算一次。由 train-check 调用：check_env.py <grpo|judge-sft>"""
import glob, importlib, importlib.metadata as meta, os, subprocess, sys, time, warnings
from pathlib import Path

name, problems = sys.argv[1], []
os.environ.setdefault('USE_HUB_KERNELS', 'NO')  # 和训练脚本一样，只用装在本机的计算核心
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('VLLM_LOGGING_LEVEL', 'ERROR')
os.environ.setdefault('TRITON_DEFAULT_FP_FUSION', '1')  # 本来就是这样，写明了 Triton 3.9 就不再警告
warnings.filterwarnings('ignore')


def card(what):
    """问 nvidia-smi 要用的那块卡。没有显卡，或者它出错了（错误信息也写在 stdout 里），就是空的。"""
    try:
        answer = subprocess.run(['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES') or '0', f'--query-gpu={what}', '--format=csv,noheader,nounits'],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    return '' if answer.returncode else answer.stdout.strip()


kept = Path('/opt/venvs/.card')  # 开机时 train-prepare 记下的显卡
newer = 'RTX PRO' in (card('name') or (kept.read_text() if kept.exists() else ''))  # RTX PRO 6000 要更新的 Triton
want = {'causal-conv1d': '1.7.0'}
for file in [*sorted(glob.glob('/opt/env/[1-4]-*.txt')), f'/opt/env/5-{name}.txt', *[f'/opt/env/6-blackwell-{name}.txt'] * newer]:
    for line in Path(file).read_text().splitlines():
        if '==' in line:
            package, version = line.split()[0].split('==')
            want[package] = version
for package, version in want.items():
    try:
        have = meta.version(package)
    except meta.PackageNotFoundError:
        have = '没有装'
    if have != version:
        problems.append(f'{package} 应该是 {version}，现在是 {have}')
fits = not any(line.startswith('triton ') for line in problems)
print(f'  {len(want)} 个包的版本' + (f'都对，Triton 是 {want["triton"]}' if not problems else '有问题'))
if not fits:
    problems.append('Triton 不是这种显卡要的版本。启动训练的脚本会自己换，换好了再运行一次 train-check')

began, modules = time.time(), ['torch', 'torchvision', 'torchaudio', 'triton', 'fla', 'causal_conv1d', 'transformers', 'transformers.models.qwen3_5.modeling_qwen3_5',
                               'tokenizers', 'safetensors.torch', 'vllm', 'bitsandbytes', 'wandb', 'boto3', 'openai', 'huggingface_hub']
for module in modules + (['peft', 'accelerate'] if name == 'judge-sft' else []):
    try:
        importlib.import_module(module)
    except Exception as exc:
        problems.append(f'加载 {module} 出错：{type(exc).__name__}: {str(exc)[:300]}')
try:
    from vllm import LLM, SamplingParams  # noqa: F401  exam_judge.py 用的就是这两个
except Exception as exc:
    problems.append(f'加载 vllm.LLM 出错：{type(exc).__name__}: {str(exc)[:300]}')
print(f'  加载用了 {time.time() - began:.0f} 秒')

try:  # Triton 第一次用显卡时，要在本机编译一小段 C 代码
    from triton.runtime.build import compile_module_from_src
    source = '''#include <Python.h>
static PyObject* answer(PyObject* self, PyObject* args) { return PyLong_FromLong(42); }
static PyMethodDef methods[] = {{"answer", answer, METH_NOARGS, ""}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "build_check", NULL, -1, methods};
PyMODINIT_FUNC PyInit_build_check(void) { return PyModule_Create(&module); }
'''
    assert compile_module_from_src(source, 'build_check').answer() == 42
    print('  C 编译器可以用')
except Exception as exc:
    problems.append(f'编译 C 代码出错：{type(exc).__name__}: {str(exc)[:300]}')

import torch
used = card('memory.used')
if used.isdigit() and int(used) > 1000:  # 和启动脚本同一条线。真算要用约 16 GB 显存，会挤到正在跑的训练
    print(f'  显卡正在用（{used} MiB），跳过真正的计算')
elif torch.cuda.is_available():
    try:
        print(f'  显卡：{torch.cuda.get_device_name()}，torch {torch.__version__}，CUDA {torch.version.cuda}')
        import bitsandbytes
        weight = torch.nn.Parameter(torch.ones(256, 256, device='cuda'))
        weight.grad = torch.ones_like(weight)
        bitsandbytes.optim.AdamW8bit([weight], lr=0.1).step()  # GRPO 用的优化器。显卡库没加载上的话，到这里才会报错
        assert (weight < 1).all().item(), '8-bit AdamW 没有改动参数'
        from causal_conv1d.causal_conv1d_interface import causal_conv1d_fn, causal_conv1d_ref
        some = torch.randn(2, 64, 100, device='cuda'), torch.randn(64, 4, device='cuda'), torch.randn(64, device='cuda')
        off = (causal_conv1d_fn(*some) - causal_conv1d_ref(*some)).abs().max().item()
        assert off < 1e-3, f'causal-conv1d 和普通写法差 {off}'
        print('  8-bit AdamW 和 causal-conv1d 都能算')
        # 训练前也会做的检查：编译好的线性注意力和普通写法，结果和梯度要一样，每次也要一样。27B 是 16 和 48 个头，2B 是 16 和 16 个
        sys.path.insert(0, '/opt/code/judge_data')
        import kernel_check
        if fits and not (kernel_check.right(16, 48, ['training']) if name == 'judge-sft' else kernel_check.right(16, 16, ['training', 'writing'])):
            problems.append('编译好的线性注意力在这块显卡上算得不对。不要用这台机器训练')
    except Exception as exc:
        problems.append(f'显卡计算出错：{type(exc).__name__}: {str(exc)[:300]}')
elif os.system('nvidia-smi -L > /dev/null 2>&1') == 0:
    problems.append('机器上有显卡，但 torch 用不了。多半是驱动太旧：要支持 CUDA 12.8')
else:
    print('  没有显卡，跳过真正的计算')
for line in problems:
    print('  问题：' + line)
print('  结论：' + ('有问题，见上' if problems else '没问题'))
sys.exit(bool(problems))
