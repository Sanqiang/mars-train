#!/usr/bin/env python3
"""The start scripts run_distill.sh and run_offline.sh with start_common.sh: what they refuse, what they load, and what reaches the trainer. Every command
that would need the machine (nvidia-smi, python, uv) is a stand-in that writes down how it was called. run_rl.sh is tried with its real trainer in
rehearse_online.py; here only what is special about rlhf.
  python tests/test_start.py"""
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

MEETING = Path(__file__).resolve().parent.parent / 'meeting'
failures = 0


def check(name, good, detail=''):
    global failures
    failures += not good
    print(('PASS ' if good else 'FAIL ') + name + ('' if good else f' :: {detail}'))


PYTHON = f'''#!/bin/bash
case "$*" in
  *'import json, sys'*) exec {sys.executable} "$@" ;;
''' + '''  *'import accelerate'*) [[ -f "$PLACE/accelerate" ]]; exit ;;
  *'distribution("triton")'*) [[ "${@: -1}" == "$(cat "$PLACE/triton" 2>/dev/null || echo 3.6.0)" ]]; exit ;;
  *kernel_check.py*) echo "KERNELS ${*:2}"; exit "${KERNELS:-0}" ;;
  *'connect().steps()'*) [[ -z "${B2_SILENT:-}" ]] || exit 1; cat "$PLACE/b2steps" 2>/dev/null || true ;;
  *snapshot_download*) echo "LOAD ${*:3}"; mkdir -p "${@: -1}"; echo '{}' > "${@: -1}/config.json" ;;
  -\\ *|-) cat > /dev/null; echo "CHECK teacher=${OPD_TEACHER:-}" ;;
  *train_*) echo "TRAINER $*"; env | grep -E '^(OPD|RL|HF|USE|DISTILL|GRPO|MIXED|STUDENT|OPENAI|WANDB|CUDA)' | sort ;;
  *offline_data.py*) echo DATA ;;
esac
'''


def machine(place, card='NVIDIA A100-SXM4-80GB, 81920'):
    """A folder that stands for the machine: /storage, /tmp and /notebooks lie in it, and the scripts are changed to look there."""
    for name in ('bin', 'meeting', 'storage/models/Qwen3.5-2B', 'storage/keyfacts/baseline-mixed-v2r1', 'tmp/mixed-grpo/bin', 'notebooks/.mixed-private'):
        (place / name).mkdir(parents=True)
    (place / 'storage/models/Qwen3.5-2B/config.json').write_text('{}')
    (place / 'storage/keyfacts/baseline-mixed-v2r1/lists.jsonl').write_text('{}\n')
    ask = f'#!/bin/bash\nIFS="|" read -ra cards <<< "${{CARDS:-{card}}}"\n[[ "$*" == *memory.used* ]] && echo ${{USED:-4}} || echo "${{cards[$2]:?no such card}}"\n'
    commands = {'bin/nvidia-smi': ask, 'tmp/mixed-grpo/bin/python': PYTHON, 'bin/python3': PYTHON,
                'tmp/mixed-grpo/bin/uv': '#!/bin/bash\necho "UV $*"\n[[ "$*" != *accelerate* ]] || touch "$PLACE/accelerate"\n'
                                         '[[ ! "$*" =~ triton[=-]+([0-9.]+[0-9]) ]] || echo "${BASH_REMATCH[1]}" > "$PLACE/triton"\n'}
    for name, text in commands.items():
        (place / name).write_text(text)
        (place / name).chmod(0o755)
    (place / 'tmp/mixed-grpo/bin/activate').write_text(f'export PATH={place}/tmp/mixed-grpo/bin:$PATH\n')
    for script in MEETING.glob('*.sh'):
        text = script.read_text(encoding='utf-8')
        for folder in ('/storage}', '/tmp/mixed', '/notebooks/', '/opt/blackwell'):
            text = text.replace(folder, f'{place}{folder}')
        (place / 'meeting' / script.name).write_text(text, encoding='utf-8')
    return place


def run(place, command, **env):
    """Returns the exit code, the lines printed, and the environment of the trainer. Without a terminal nothing can be asked for."""
    keep = {k: v for k, v in os.environ.items() if not re.match('OPD|RL_|HF|DISTILL|GRPO|MIXED|STUDENT|OPENAI|WANDB|USE_|OFFLINE|B2_|CUDA', k)}
    done = subprocess.run(['bash', *command.split()], cwd=place / 'meeting', text=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env={**keep, 'PLACE': str(place), 'PATH': f"{place}/bin:{os.environ['PATH']}", **env})
    lines = done.stdout.replace(str(place), '').splitlines()
    return done.returncode, lines, dict(x.split('=', 1) for x in lines if re.match('[A-Z_0-9]+=', x))


KEYS = dict(OPENAI_API_KEY='judge', WANDB_API_KEY='charts')
NINE, LARGE = 'Qwen/Qwen3.5-9B c202236235762e1c871ad0ccb60c8ee5ba337b9a', 'Qwen/Qwen3.8-27B 37561816e66b5b9153b1b64c10968c18c1e6f4a0'
with tempfile.TemporaryDirectory() as t:
    t = Path(t).resolve()
    m = machine(t / 'a')
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS)
    check('opd: loads the 9B in its fixed version, then trains 200 steps with it', code == 0 and f'LOAD {NINE} /tmp/mixed-models/Qwen3.5-9B' in lines
          and 'TRAINER -u train_distill.py' in lines and env['OPD_TEACHER'] == '/tmp/mixed-models/Qwen3.5-9B' and env['RL_MAX_STEPS'] == '200', lines)
    check('opd: the student from the storage, the key facts of v2r1 as its own copy, nothing looked up any more', env['HF_HUB_OFFLINE'] == '1'
          and env['STUDENT_MODEL_PATH'] == '/storage/models/Qwen3.5-2B' and env['MIXED_KEYFACTS_DIR'] == '/storage/keyfacts/baseline-mixed-opd'
          and (m / 'storage/keyfacts/baseline-mixed-opd/lists.jsonl').is_file(), env)
    check('the trainer gets both keys', env['OPENAI_API_KEY'] == 'judge' and env['WANDB_API_KEY'] == 'charts')
    code, lines, env = run(m, 'run_distill.sh opd --score', OPENAI_API_KEY='judge')
    check('opd --score: no W&B key is needed', code == 0 and 'TRAINER -u train_distill.py --score' in lines, lines)
    code, lines, env = run(m, 'run_distill.sh opd --check')
    check('opd --check: no key is needed', code == 0 and 'CHECK teacher=/tmp/mixed-models/Qwen3.5-9B' in lines and not any('TRAINER' in x for x in lines), lines)
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS, OPD_TEACHER='Qwen/Qwen3.8-27B', OPD_TEACHER_BITS='4', RL_MAX_STEPS='420', RL_RUN_SUFFIX='-27b')
    check('opd with a packed 27B: its fixed version, accelerate, the steps asked for, a name of its own', code == 0 and 'UV pip install accelerate==1.16.0' in lines
          and f'LOAD {LARGE} /tmp/mixed-models/Qwen3.8-27B' in lines and (env['OPD_TEACHER_BITS'], env['RL_MAX_STEPS']) == ('4', '420')
          and env['MIXED_KEYFACTS_DIR'].endswith('baseline-mixed-opd-27b'), lines)
    (m / 'storage/models/Qwen3.5-9B').mkdir()
    (m / 'storage/models/Qwen3.5-9B/config.json').write_text('{}')
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS)
    check('a teacher that lies in the storage is not loaded', env.get('OPD_TEACHER') == '/storage/models/Qwen3.5-9B' and not any('LOAD' in x for x in lines), lines)
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS, OPD_TEACHER=str(m / 'storage/models/Qwen3.5-2B'))
    check('a teacher given as a folder', env.get('OPD_TEACHER') == '/storage/models/Qwen3.5-2B', lines)
    code, lines, env = run(m, 'run_distill.sh opd --score', OPENAI_API_KEY='judge', OPD_TEACHER='Qwen/Qwen3.5-2B', DISTILL_SETTINGS='{"show_facts": true}')
    check('the student itself as the teacher that is scored: the same folder, nothing is loaded', code == 0 and env['OPD_TEACHER'] == env['STUDENT_MODEL_PATH']
          and not any('LOAD' in x for x in lines), lines)
    code, lines, env = run(m, 'run_distill.sh sdpo', **KEYS)
    check('sdpo: no teacher, and the usual number of steps', code == 0 and not env.get('OPD_TEACHER') and 'RL_MAX_STEPS' not in env, lines)
    code, lines, env = run(m, 'run_offline.sh dpo', **KEYS, RL_SETTINGS='{"hi": 1.5}')
    check('dpo: first the data, then the trainer, without the settings of the online methods', code == 0 and 'RL_SETTINGS' not in env
          and [x for x in lines if x in ('DATA', 'TRAINER -u train_offline.py dpo')] == ['DATA', 'TRAINER -u train_offline.py dpo'], lines)
    code, lines, env = run(m, 'run_offline.sh reward_model', WANDB_API_KEY='charts')
    check('reward_model: no judge key is needed', code == 0 and 'TRAINER -u train_offline.py reward_model' in lines, lines)

    code, lines, env = run(m, 'run_rl.sh rlhf', **KEYS)
    check('rlhf without a reward model: ends at once and says what comes first', code == 4 and len(lines) == 1 and 'run_offline.sh reward_model' in lines[0], lines)
    code, lines, env = run(m, 'run_rl.sh rlhf', **KEYS, RL_REWARD_MODEL='/somewhere/step_300')
    check('rlhf with a reward model that is named', code == 0 and 'TRAINER -u train_rl.py' in lines and env['RL_REWARD_MODEL'] == '/somewhere/step_300', lines)
    (m / 'storage/checkpoints/baseline-mixed-reward-model').mkdir(parents=True)
    (m / 'storage/checkpoints/baseline-mixed-reward-model/rewards.json').write_text('{"20": 0.8}')
    code, lines, env = run(m, 'run_rl.sh rlhf', **KEYS)
    check('rlhf after run_offline.sh reward_model: the trainer finds it by itself', code == 0 and 'TRAINER -u train_rl.py' in lines and env['RL_ALGO'] == 'rlhf'
          and 'RL_REWARD_MODEL' not in env, lines)

    private, saved = m / 'notebooks/.mixed-private/openai_api_key', m / 'notebooks/setup_and_download.sh'
    private.write_text('from the file')  # no line break at its end
    saved.write_text('export OTHER=1\nexport WANDB_API_KEY=saved\n')
    code, lines, env = run(m, 'run_distill.sh sdft')
    check('the keys from the files of the finished runs', code == 0 and (env['OPENAI_API_KEY'], env['WANDB_API_KEY']) == ('from the file', 'saved')
          and 'OTHER' not in env, lines)
    private.unlink()
    early = lambda lines: not any('[Start]' in x for x in lines)
    code, lines, env = run(m, 'run_distill.sh opd')
    check('no judge key: ends at once', code == 2 and early(lines) and 'Set OPENAI_API_KEY' in lines[-1], lines)
    saved.write_text('nothing here\n')
    code, lines, env = run(m, 'run_offline.sh dpo', OPENAI_API_KEY='judge')
    check('no W&B key: ends at once', code == 2 and early(lines) and 'Set WANDB_API_KEY' in lines[-1], lines)
    code, lines, env = run(m, 'run_offline.sh dpo', OPENAI_API_KEY='judge', USE_WANDB='0')
    check('unless the run is meant to be without charts', code == 0 and env['USE_WANDB'] == '0', lines)

    # ---- the variants
    code, lines, env = run(m, 'run_distill.sh --list')
    told = {line.split()[0] for line in lines if line.startswith('  ')}
    sys.path[:0] = [str(MEETING.parent)]
    from rl_algos.distill import DISTILL
    from rl_algos.opd import OPD_VARIANTS
    from rl_algos.opd_scores import OPD_SCORED
    from rl_algos.opd_words import OPD_WORDS
    every = {**DISTILL, **OPD_VARIANTS, **OPD_SCORED, **OPD_WORDS}
    check(f'--list: a line for each of {len(every)} methods, and no other', code == 0 and told == {*every}, told ^ {*every})
    for name, kind in every.items():
        if name == 'mopd':
            continue
        code, lines, env = run(m, f'run_distill.sh {name}', OPENAI_API_KEY='judge', USE_WANDB='0')
        strong, wanted = kind.teacher == 'strong', dict(opsd='100', crisp='100', sdpo=None, sdft=None).get(name, '200')
        good = code == 0 and env['DISTILL_ALGO'] == name and bool(env['OPD_TEACHER']) == strong and env.get('RL_MAX_STEPS') == wanted
        check(f'{name}: {"has the 9B as teacher" if strong else "needs no other model"}, {wanted or "the usual number of"} steps', good, lines)
    code, lines, env = run(m, 'run_distill.sh mopd', **KEYS)
    check('mopd without its teachers: ends before anything is loaded', code == 2 and 'OPD_TEACHERS' in lines[0] and len(lines) == 1, lines)
    code, lines, env = run(m, 'run_distill.sh mopd --score', **KEYS, OPD_TEACHERS='{"AISHELL4": "Qwen/Qwen3.5-9B", "other": "Qwen/Qwen3.8-27B"}')
    check('mopd --score: says how, before anything is loaded', code == 2 and 'one by one' in lines[0] and len(lines) == 1, lines)
    code, lines, env = run(m, 'run_distill.sh gad', **KEYS, OPD_TEACHER='')
    check('gad with an empty OPD_TEACHER: no other model, the summaries of people', code == 0 and env['OPD_TEACHER'] == '', lines)
    mix = {'Qwen/Qwen3.5-9B': 1, str(m / 'storage/models/Qwen3.5-2B'): 1, 'base': -1}
    code, lines, env = run(m, 'run_distill.sh opd --score', OPENAI_API_KEY='judge', OPD_TEACHERS=json.dumps(mix))
    check('a teacher made of several models: names become folders, folders and "base" stay, the weights too', code == 0 and json.loads(env['OPD_TEACHERS'])
          == {'/storage/models/Qwen3.5-9B': 1, '/storage/models/Qwen3.5-2B': 1, 'base': -1} and env['OPD_TEACHER'] == '', lines)
    route = {'AISHELL4': 'Qwen/Qwen3.5-9B', 'other': str(m / 'storage/models/Qwen3.5-2B')}
    code, lines, env = run(m, 'run_distill.sh mopd', **KEYS, OPD_TEACHERS=json.dumps(route))
    check('mopd: a teacher for every source', code == 0 and json.loads(env['OPD_TEACHERS'])
          == {'AISHELL4': '/storage/models/Qwen3.5-9B', 'other': '/storage/models/Qwen3.5-2B'}, lines)

    from rl_algos.dpo import DPO_VARIANTS
    code, lines, env = run(m, 'run_offline.sh --list')
    told, every = {line.split()[0] for line in lines if line.startswith('  ')}, {*'dpo ipo simpo orpo kto best_of_n reviser reward_model'.split(), *DPO_VARIANTS} - {'step_dpo'}
    check(f'run_offline.sh --list: a line for each of {len(every)} methods, and no other', code == 0 and told == every, told ^ every)
    for name in sorted(every):
        code, lines, env = run(m, f'run_offline.sh {name}', **KEYS)
        check(f'{name}: starts, with a copy of the key facts under its own name', code == 0 and f'TRAINER -u train_offline.py {name}' in lines
              and env['MIXED_KEYFACTS_DIR'].endswith('baseline-mixed-' + name.replace('_', '-')), lines)
    for name, hint in (('step_dpo', 'toy/train_dpo.py'), ('online_dpo', 'run_rl.sh online_dpo')):
        code, lines, env = run(m, f'run_offline.sh {name}', **KEYS)
        check(f'refused: {name}, with the way to it', code == 2 and len(lines) == 2 and hint in lines[1], lines)
    code, lines, env = run(m, 'run_rl.sh online_dpo', **KEYS)
    check('online_dpo: starts the online trainer', code == 0 and 'TRAINER -u train_rl.py' in lines and env['RL_ALGO'] == 'online_dpo', lines)

    # ---- the second copy of the checkpoints in B2: only when it is asked for
    B2 = dict(B2_BUCKET='b', B2_ENDPOINT='e', B2_KEY_ID='i', B2_APPLICATION_KEY='k')
    for name, settings in (('no B2 settings', {}), ('with them, but not asked for', B2)):
        code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **settings)
        check(f'{name}: the checkpoints stay here', code == 0 and env.get('MIXED_LOCAL_ONLY') == '1' and 'RL_SAVE_EVERY' not in env and any('RL_B2=1' in x for x in lines), lines)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2, RL_B2='1')
    check('RL_B2=1: a copy in B2, every 20 steps', code == 0 and 'MIXED_LOCAL_ONLY' not in env and env.get('RL_SAVE_EVERY') == '20', lines)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **{**B2, 'B2_BUCKET': ''}, RL_B2='1')
    check('RL_B2=1 without a setting: refused', code == 2 and 'needs B2_BUCKET' in lines[-1], lines)
    (m / 'b2steps').write_text('20 40\n')
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2)
    check('B2 holds checkpoints of this run, and nothing is here: it does not begin again unasked', code == 2 and 'RL_B2=1 goes on' in lines[-1], lines)
    (m / 'storage/checkpoints/baseline-mixed-grpo').mkdir(parents=True)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2)
    check('nor when only an empty folder is here', code == 2 and 'RL_B2=1 goes on' in lines[-1], lines)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2, B2_SILENT='1')
    check('nor when B2 does not answer', code == 2 and 'did not say' in lines[-1], lines)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **{**B2, 'B2_BUCKET': ''}, B2_SILENT='1')
    check('unless it is told to do without B2', code == 0 and 'TRAINER -u train_rl.py' in lines, lines)
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2, RL_B2='1')
    check('with RL_B2=1 it goes on', code == 0 and 'TRAINER -u train_rl.py' in lines, lines)
    (m / 'b2steps').unlink()
    (m / 'storage/checkpoints/baseline-mixed-grpo/rewards.json').write_text('{"20": 0.7}')
    code, lines, env = run(m, 'run_rl.sh grpo', **KEYS, **B2, RL_B2='1')
    check('RL_B2=1 for a run that was started without: refused', code == 2 and 'started without' in lines[-1], lines)

    # ---- the cards
    small, ada, sxm = 'NVIDIA A100-PCIE-40GB, 40960', 'NVIDIA RTX 6000 Ada Generation, 49140', 'NVIDIA A100-SXM4-80GB, 81920'
    pro = [f'NVIDIA RTX PRO 6000 Blackwell {x} Edition, 97887' for x in ('Workstation', 'Server', 'Max-Q Workstation')]
    special = lambda lines: [x for x in lines if x.startswith(('UV', 'KERNELS', 'TRAINER'))]
    student, trainer = 'KERNELS /storage/models/Qwen3.5-2B training writing --once', 'TRAINER -u train_rl.py'
    for card in (sxm, 'NVIDIA A100 80GB PCIe, 81920'):
        code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=card)
        check(f'accepted, with the packages as they are: {card}', code == 0 and env.get('CUDA_VISIBLE_DEVICES') == '0' and special(lines) == [trainer], lines)
    for i, card in enumerate(pro):
        code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=card)
        newer = ['UV pip install --no-deps --reinstall-package triton triton==3.9.0'] * (i == 0)
        check(f'accepted, with {"a newer Triton" if newer else "the Triton it has got by now"} and a check of what is compiled: {card}',
              code == 0 and env.get('CUDA_VISIBLE_DEVICES') == '0' and special(lines) == [*newer, student, trainer], lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=pro[1], KERNELS='3')
    check('that check finds wrong numbers: no training', code == 3 and special(lines) == [student] and lines[-1] == student, lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=pro[1], KERNELS='1')
    check('it breaks off: no training either, and it says so', code == 3 and special(lines) == [student] and 'did not finish' in lines[-1], lines)
    code, lines, env = run(m, 'run_offline.sh dpo', **KEYS, CARDS=pro[1])
    check('run_offline.sh asks for it too', special(lines) == [student, 'TRAINER -u train_offline.py dpo'], lines)
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS, CARDS=pro[1])
    check('run_distill.sh also for the teacher, which only reads and writes', special(lines)
          == [student, 'KERNELS /storage/models/Qwen3.5-9B writing --once', 'TRAINER -u train_distill.py'], lines)
    code, lines, env = run(m, 'run_distill.sh mopd', **KEYS, CARDS=pro[1], OPD_TEACHERS=json.dumps({'AISHELL4': 'Qwen/Qwen3.5-9B', 'other': LARGE.split()[0]}))
    check('... or for each of several teachers', code == 0 and [x.split()[1] for x in special(lines) if x.startswith('KERNELS')]
          == ['/storage/models/Qwen3.5-2B', '/storage/models/Qwen3.5-9B', '/tmp/mixed-models/Qwen3.8-27B'], lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=sxm)
    check('back on an A100: its own Triton again', code == 0 and special(lines) == ['UV pip install --no-deps --reinstall-package triton triton==3.6.0', trainer], lines)
    (m / 'opt/blackwell/grpo').mkdir(parents=True)
    (m / 'opt/blackwell/grpo/triton-3.9.0-cp311-cp311-manylinux_2_28_x86_64.whl').touch()
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=pro[0])
    check('in the Docker image the newer one comes from its disk', code == 0
          and special(lines) == ['UV pip install --no-deps --reinstall-package triton /opt/blackwell/grpo/triton-3.9.0-cp311-cp311-manylinux_2_28_x86_64.whl', student, trainer], lines)
    for card in (small, ada, 'NVIDIA H200, 143771', 'NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 1g.24gb, 24192'):
        code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=card)
        check(f'refused: {card}', code == 3 and card in lines[0], lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=f'{pro[0]}|{pro[0]}')
    check('two cards: the first is used', code == 0 and env.get('CUDA_VISIBLE_DEVICES') == '0', lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, CARDS=f'{small}|{pro[0]}', CUDA_VISIBLE_DEVICES='1')
    check('or the one that is named', code == 0 and env.get('CUDA_VISIBLE_DEVICES') == '1' and env.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID', lines)
    code, lines, env = run(m, 'run_rl.sh gspo', **KEYS, USED='24576')
    check('refused: another program holds the GPU', code == 3 and '24576 MiB' in lines[0], lines)

    for command in ('run_distill.sh', 'run_distill.sh ppo', 'run_distill.sh opd --scores', 'run_distill.sh opd --score more',
                    'run_offline.sh', 'run_offline.sh gspo', 'run_offline.sh dpo --score', 'run_offline.sh dpop extra'):
        code, lines, env = run(m, command, **KEYS)
        check(f'refused: {command}', code == 2 and lines[0].startswith('Usage'), lines)
    code, lines, env = run(m, 'run_distill.sh sdpo --score', **KEYS)
    check('refused: the score of a teacher that is the model itself', code == 2 and 'taught by the model itself' in lines[0], lines)
    code, lines, env = run(m, 'run_distill.sh opcd', **KEYS, OPD_CONTEXT='/nowhere/text')
    check('refused: a context that is not there', code == 2 and 'OPD_CONTEXT' in lines[0], lines)
    code, lines, env = run(m, 'run_distill.sh opd', **KEYS, OPD_TEACHER='/nowhere/model')
    check('refused: a teacher that is neither a folder nor a name', code == 2 and 'neither' in lines[0], lines)
    shutil.rmtree(m / 'storage/keyfacts')
    code, lines, env = run(m, 'run_distill.sh sdpo', **KEYS)
    check('no key facts to copy: said clearly', code == 4 and 'No key-fact lists' in lines[-1], lines)
    small = machine(t / 'b', 'NVIDIA A100-PCIE-40GB, 40960')
    code, lines, env = run(small, 'run_distill.sh opd', **KEYS)
    check('refused by the others too: another card', code == 3 and 'one A100 with 80 GB' in lines[0], lines)

print('RESULT:', 'all passed' if not failures else f'{failures} FAILED')
sys.exit(1 if failures else 0)
