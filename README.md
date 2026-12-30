# 训练镜像 mars-train

一个公开的 Docker 镜像，装好了两种训练的环境和代码。换一台有 A100 80GB 或 RTX PRO 6000 的机器，拉下来就能用，不用再装包，版本也不会变。

```
ghcr.io/sanqiang/mars-train:latest
```

| 训练 | 怎么启动 | 上过显卡吗 |
|---|---|---|
| 裁判 SFT：Qwen3.8-27B 加 LoRA | `bash /notebooks/judge_data/start_sft.sh` | 在 A100 上跑过 281 步（一共 576 步） |
| GRPO 和其他 RL 算法：Qwen3.5-2B 写会议摘要 | `bash /notebooks/rl/meeting/run_rl.sh grpo` | **程序还没有**，它是重写过的，设置和跑完的 v2r1 一样。环境上过：别的程序用它在 RTX PRO 6000 上训练过 64 步 |

- **版本和当初一样**：Python 3.11.7、torch 2.10.0（CUDA 12.8）、vLLM 0.19.1、transformers 5.27.1。W&B 记下了那两次训练各装了什么：GRPO 197 个包，裁判 SFT 199 个包，镜像里逐个对过，没有差别。只有 RTX PRO 6000 例外，见下面。
- **为什么有两套环境**：27B 必须用 flash-linear-attention 0.6.0，GRPO 用的是 0.6.1。它们在 `/tmp/judge-sft` 和 `/tmp/mixed-grpo`，启动脚本自己会用对。

## 用什么显卡，去哪里租

| 显卡 | 行不行 |
|---|---|
| A100，80 GB（SXM4、PCIE） | 行。两次训练都是在它上面跑的 |
| RTX PRO 6000 Blackwell，96 GB（Workstation、Server、Max-Q） | 行，要换上更新的 Triton，镜像会自己换。GRPO 那套环境换成 3.9.0 以后，在真卡上用过；裁判那套**还没有** |
| 别的 | 训练脚本会拒绝启动 |

**RTX PRO 6000 为什么要换 Triton**：Triton 在机器上现场编译模型的计算核心。两次训练用的 3.6.0 对这种卡来说[太旧](https://github.com/fla-org/flash-linear-attention/blob/main/INSTALL.md)，可能中途报错，也可能[悄悄算错](https://github.com/triton-lang/triton/issues/10590)。

- 第一次开机时，镜像看到这种卡就自己换：GRPO 那套换成 3.9.0，裁判那套换成 3.8.0（它验证用的 vLLM 在 3.9.0 上编译不了）。安装包在镜像里，几十秒。
- 训练前，脚本会先核对显卡算得对不对。第一次要几分钟，不对就不训练。
- `20261229` 开头的旧标签没有这一步，别在这种卡上用。`/notebooks` 是从那时留下来的话，里面的旧代码也没有：先把 `rl` 和 `judge_data` 两个文件夹改名，再运行 `train-prepare`。自己的机器上，存着的 `latest` 也可能还是那天的：先运行 `docker pull ghcr.io/sanqiang/mars-train:latest`，删掉旧容器重新启动，再改名。

一次训练用一块卡。机器上有几块时用第一块；想用另一块，在命令前面加 `CUDA_VISIBLE_DEVICES=1`。

| 去哪里 | 怎么用 |
|---|---|
| vast.ai | [docs/vast.md](docs/vast.md) |
| clore.ai | [docs/clore.md](docs/clore.md) |
| Paperspace、自己的机器 | 见下面 |

## 镜像里没有什么

| 没有 | 从哪来 |
|---|---|
| 密钥 | 启动时给，或者在终端里按提示粘贴 |
| 会议数据、关键事实清单、训练断点 | `/storage`。Paperspace 上是现成的。别的机器上，GRPO 的数据用 `train-data` 从 B2 下载，裁判 SFT 的要自己拷过去 |
| 模型权重 | 启动脚本自动从 Hugging Face 下载，版本固定：2B 约 5 GB，27B 约 56 GB。Paperspace 关机会清空 `/tmp`，所以每次开机都要重新下载 |

## 在 Paperspace 上用

新建 notebook 时选 Start from Scratch，机器选 Free-A100-80G，设成 Private，再打开 **Advanced options**，在 Container 那一栏填：

| 栏目 | 填什么 |
|---|---|
| Container Name | `ghcr.io/sanqiang/mars-train:latest` |
| Registry Username、Registry Password | 空着，镜像是公开的 |
| Command | 下面这一行 |

```
jupyter lab --allow-root --ip=0.0.0.0 --no-browser --ServerApp.trust_xheaders=True --ServerApp.disable_check_xsrf=False --ServerApp.allow_remote_access=True --ServerApp.allow_origin='*' --ServerApp.allow_credentials=True
```

打开一个终端，代码会自动放进 `/notebooks`。先运行 `train-check`，它会告诉你还缺什么。

## 在别的机器上用

机器要有上面那两种显卡之一、NVIDIA 驱动 570 或更新、Docker 和 NVIDIA Container Toolkit。先启动，再进去：

```bash
docker run -d --pull always --name mars --gpus all --shm-size=16g -v /data/storage:/storage -v /data/notebooks:/notebooks -v /data/tmp:/tmp --env-file keys.env ghcr.io/sanqiang/mars-train:latest
```

```bash
docker exec -it mars bash
```

- **三个文件夹**：`/data/storage` 放数据和断点，`/data/notebooks` 放代码和日志，`/data/tmp` 放下载的模型。都在容器外面，删掉容器也不会丢。裁判 SFT 要求 `/data/tmp` 有约 115 GB 空位。
- **密钥**：自己写一个 `keys.env`，一行一个，例如 `WANDB_API_KEY=……`、`OPENAI_API_KEY=……`。裁判 SFT 不需要 OpenAI 的密钥。这个文件别上传到任何地方。
- **离开**：输入 `exit`，训练继续跑。`docker stop mars` 才会停下，断点还在。
- **要 Jupyter**：在第一条命令里加 `-p 8888:8888 -e JUPYTER_TOKEN=自己编的口令`，再用浏览器打开 `http://机器地址:8888`。
- **要 SSH**：加 `-p 2222:22 -e SSH_KEY="你的公钥"`，再用 `ssh -p 2222 root@机器地址` 进去。

## 进去以后

| 命令 | 做什么 |
|---|---|
| `train-check` | 查环境、显卡、硬盘、数据、断点、密钥，看还缺什么。有显卡时会真的算一小段，RTX PRO 6000 上第一次要几分钟；显卡正在训练就不算。不花钱 |
| `train-data` | 从你的 B2 把 RL 训练的会议数据和关键事实清单下载到 `/storage`，已经有的不再下载 |
| `train-data rollouts` | 从你的 W&B 下载 v2r1 的旧摘要和评分（438 MB）。DPO 等用 `run_offline.sh` 的算法才要 |
| `train-data model` | 从你的 B2 下载 v2r1 最好的模型。想接着它往下训练时才要。后面加别的训练的名字，就下载那个训练的 |
| `train-pack` | 训练完，把最好的模型打成一个文件，好从租来的机器上拿走 |
| `bash /notebooks/judge_data/start_sft.sh` | 启动裁判 SFT，有断点就接着跑。加 `--status` 看进度 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo --check` | 只检查 GRPO 的数据和设置，不花钱 |
| `RL_MAX_STEPS=10 RL_RUN_SUFFIX=-trial bash /notebooks/rl/meeting/run_rl.sh grpo` | 先试 10 步。裁判 Luna 约 $0.7，租机器的钱另算 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo` | 完整的 420 步，在 A100 上要 16 到 18 小时。裁判 Luna 约 $30，租机器的钱另算。`grpo` 的设置就是 v2r1 的，那次已经跑完了；换成别的名字，例如 `gspo`，就训练别的算法 |

`/notebooks` 里已经有的文件，镜像不会去动。所以改过的代码不会丢，但换了新镜像也不会自动更新：想用新镜像里的代码，先把旧文件夹改名，再运行 `train-prepare`。

## 改了代码，重新做镜像

1. 运行 `python3 组装.py`，它把配方和最新的代码放进 `repo/`，并检查里面没有密钥。
2. 把 `repo/` 里有变化的文件传到 GitHub 仓库。
3. 在 GitHub 上点 Actions → 打包训练镜像 → Run workflow。做好以后，`latest` 就是新镜像，另外还有一个带日期的标签。

仓库和镜像都是公开的，所以密钥、会议内容、用它们训练出来的模型，都不要放进来。

## 检查过什么

打包时自动检查，有一项不过就不会发布：

- 每个包的版本和文件指纹，能不能加载，编译器能不能用。
- 装在镜像里的显卡程序，A100 和 RTX PRO 6000 都能用。
- 装作有一块 RTX PRO 6000：断网也能换上更新的 Triton，训练和验证用到的计算核心都能为它编译，也放得下。
- 断网时，两种训练的准备脚本都能走完，不用再装任何东西。
- RL 代码的全部单元测试，再用很小的假模型把 `train_rl.py` 从头训练一遍。
- 裁判 SFT 读数据、分词、排训练计划、算验证分数。
- 装作 vast.ai、照 clore.ai 的做法各开几次机，再用 Paperspace 的命令开一次：Jupyter 和 SSH 都能进，密钥、代码、两套训练环境都在，在 notebook 里也能用。
- `train-data` 能把东西原样拿回来（用的是假的 B2 和 W&B）。

**还没试过的：**

- 用这里的程序真的训练。GitHub 的机器没有显卡，每换一种机器，先运行 `train-check`，它会真的算一小段。
- 裁判 SFT 用 RTX PRO 6000。
- 在 clore.ai 和 Paperspace 上开机，从真的 B2 和 W&B 下载，把断点存到 B2 再换一台机器接着跑。填法来自它们的官方文档和公开的程序。vast.ai 上开过一次：能进去，`train-check` 也能用。
