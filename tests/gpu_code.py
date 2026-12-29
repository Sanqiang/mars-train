"""镜像里编译好的显卡程序，A100（代号 80）和 RTX PRO 6000 Blackwell（代号 120）能不能用。没有显卡也能查：直接看文件里装了给哪几代显卡的代码。
少了哪一代，在那种显卡上一运行就会报 no kernel image is available。运行：<环境的 python> /tests/gpu_code.py"""
import collections, mmap, struct, sys
from pathlib import Path

import torch

CARDS = {80: 'A100', 120: 'RTX PRO 6000'}
FAT = struct.pack('<I', 0xBA55ED50)  # 每包显卡代码开头的记号


def generations(path):
    """{代号: 有几份}。每包里一份接一份：类别（1 是 PTX，2 是直接能跑的代码）、头的长度、内容的长度、给哪一代。"""
    found = collections.Counter()
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        at = m.find(FAT)
        while at >= 0:
            version, head, size = struct.unpack_from('<HHQ', m, at + 4)
            place, end = at + head, at + head + size
            if version != 1 or head != 16 or end > len(m):  # 只是碰巧一样的四个字节
                at = m.find(FAT, at + 4)
                continue
            while place + 32 <= end:
                kind, _, length, body = struct.unpack_from('<HHIQ', m, place)
                if kind not in (1, 2) or length < 32:
                    break
                found[('PTX ' if kind == 1 else '') + str(struct.unpack_from('<I', m, place + 28)[0])] += 1
                place += length + body
            at = m.find(FAT, max(end, at + 4))
    return found


site, bad = Path(torch.__file__).parent.parent, []
flags = torch._C._cuda_getArchFlags().split()
print('      torch 自己：', *flags)
bad += [f'torch 没有给 {card} 的代码' for number, card in CARDS.items() if f'sm_{number}' not in flags]
checked = 0
for file in sorted(site.rglob('*.so*')):
    if file.is_symlink() or file.stat().st_size < 1000 or file.parts[len(site.parts)] in ('torch', 'nvidia'):  # torch 上面查过了；nvidia 是 CUDA 12.8 自带的库
        continue
    found = generations(file)
    if not found or ('bitsandbytes' in file.name and f'cuda{torch.version.cuda.replace(".", "")}' not in file.name):  # bitsandbytes 每个 CUDA 版本一个文件，只用一个
        continue
    checked += 1
    print('     ', file.relative_to(site), dict(sorted(found.items())))
    bad += [f'{file.relative_to(site)} 没有给 {card} 的代码' for number, card in CARDS.items() if not found[str(number)]]
names = 'vllm causal_conv1d bitsandbytes'.split()
print(f'      查了 {checked} 个文件')
if checked < len(names):
    bad.append('应该至少查到 ' + '、'.join(names) + ' 三个')
sys.exit('\n'.join(bad) if bad else 0)
