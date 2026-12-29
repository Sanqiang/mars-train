# 训练镜像 mars-train

一个公开的 Docker 镜像，装好了两种训练的环境和代码。换一台有 A100 80GB 的机器，拉下来就能用，不用再装包，版本也不会变。

```
ghcr.io/sanqiang/mars-train:latest
```

| 训练 | 怎么启动 | 上过显卡吗 |
|---|---|---|
| 裁判 SFT：Qwen3.8-27B 加 LoRA | `bash /notebooks/judge_data/start_sft.sh` | 在 A100 上跑过 281 步（一共 576 步） |
| GRPO 和其他 RL 算法：Qwen3.5-2B 写会议摘要 | `bash /notebooks/rl/meeting/run_rl.sh grpo` | **还没有**。这是重写过的程序，设置和跑完的 v2r1 一样 |

- **版本和当初一样**：Python 3.11.7、torch 2.10.0（CUDA 12.8）、vLLM 0.19.1、transformers 5.27.1。W&B 记下了那两次训练各装了什么：GRPO 197 个包，裁判 SFT 199 个包，镜像里逐个对过，没有差别。
- **为什么有两套环境**：27B 必须用 flash-linear-attention 0.6.0，GRPO 用的是 0.6.1。它们在 `/tmp/judge-sft` 和 `/tmp/mixed-grpo`，启动脚本自己会用对。

## 镜像里没有什么

| 没有 | 从哪来 |
|---|---|
| 密钥 | 启动时给，或者在终端里按提示粘贴 |
| 会议数据、关键事实清单、训练断点 | `/storage`。Paperspace 上是现成的。别的机器上，GRPO 的数据用 `train-data` 从 B2 下载，裁判 SFT 的要自己拷过去 |
| 模型权重 | 启动脚本自动从 Hugging Face 下载，版本固定：2B 约 5 GB，27B 约 56 GB。Paperspace 关机会清空 `/tmp`，所以每次开机都要重新下载 |

## 在 vast.ai 上用

**1. 填密钥**。在 vast.ai 的 Account 页面，Environment Variables 那一栏填，填完点 **Save Edits**。以后每台机器的终端和 notebook 里都有。

| 名字 | 用在哪 |
|---|---|
| `WANDB_API_KEY` | 画曲线 |
| `OPENAI_API_KEY` | GRPO 的裁判 Luna，按次收费。裁判 SFT 不用 |
| `B2_BUCKET`、`B2_ENDPOINT`、`B2_KEY_ID`、`B2_APPLICATION_KEY` | 用 `train-data` 下载会议数据。在 B2 新建一个只能进这一个桶、Read Only 的密钥 |

**2. 建一个模板**（Templates → New）。页面有新旧两种，看到哪种就按哪种填。名字随便起，不要设成公开。

| 填什么 | 旧页面 | 新页面 |
|---|---|---|
| 镜像 | Image Path:Tag：`ghcr.io/sanqiang/mars-train:标签` | Registry 选 GitHub (ghcr.io)，Image 填 `sanqiang/mars-train`，Tag 填标签 |
| 打开方式 | Jupyter-python notebook + SSH，再去掉 Jupyter direct HTTPS 的勾 | Jupyter + SSH |
| 网页从哪个文件夹看起 | Docker Options：`-e JUPYTER_DIR=/` | Environment variables：`JUPYTER_DIR` = `/` |
| 硬盘 | Disk Space：200 GB | Container disk 选 Custom，200 GB |
| On-start Script | 空着 | 空着 |

- **标签**：用[这一页](https://github.com/Sanqiang/mars-train/pkgs/container/mars-train)最新的、带日期的那个，别用 `latest`：机器上可能留着旧的 `latest`。
- **Jupyter direct HTTPS**：去掉勾，网页就走 vast.ai 的中转，传大文件慢一些。新页面没有这个勾，一定是直连，Mac 要先[装一次 vast.ai 的证书](https://docs.vast.ai/guides/instances/connect/jupyter)，不然浏览器会拦住。
- **硬盘**：开机以后不能再改。只跑一次 GRPO，100 GB 也够。

**3. 选机器，点 Rent**。

| 看哪里 | 选什么 |
|---|---|
| 显卡 | 1 块 A100，显存 80 GB。SXM4 和 PCIE 都行 |
| CUDA、内存 | 12.8 或更新；90 GB 或更多 |
| Max Duration（最长能租多久） | 3 天以上。到期会停机，再过 48 小时可能被删 |
| 地点 | 训练 GRPO 要选 OpenAI 开放的国家，不然裁判 Luna 会拒绝（错误 403） |
| Secure Cloud | 正规机房，更安全。机器是别人的，上面会有你的密钥和会议数据 |

第一次要下载约 6 GB 的镜像，可能要等 10 分钟到 1 小时，这段时间不收显卡的钱。

**4. 打开终端**。点机器卡片上的 Open 或 Jupyter 按钮，开一个 Terminal。代码已经在 `/notebooks` 里。

| 顺序 | 命令 | 做什么 |
|---|---|---|
| 1 | `train-check` | 看这台机器行不行，还缺什么 |
| 2 | `train-data` | 从 B2 把 RL 训练的会议数据和关键事实清单下载到 `/storage`。每台新机器做一次 |
| 3 | 见下面“进去以后” | 开始训练。关掉网页，训练照样跑；再点 Jupyter 按钮能回到原来的终端 |

- **notebook**：新建时选“GRPO / RL 训练环境”或“裁判 SFT 训练环境”，就能直接用训练的那套 torch。默认的 Python 3 里没有 torch。用完点 Kernel → Shut Down Kernel，不然它占着显存，训练不会启动。
- **裁判 SFT**：它的数据和断点只在 Paperspace 的 `/storage` 里，要先拷过来：`judge_data/sft_v1`、`judge_data/qwen38_tokenizer` 和整个 `judge_sft/judge-sft-qwen38-27b-v1`。

**5. 花钱的地方**

- **流量另外收费**，每台机器价格不同：鼠标停在价格上，看 Internet 那一行。所以在 vast.ai 上，断点默认只存在这台机器，不传到 B2。
- **想让断点也存一份到 B2**：在命令前面加 `RL_B2=1`，例如 `RL_B2=1 bash /notebooks/rl/meeting/run_rl.sh grpo`。420 步要往外传约 240 GB，按 $4 到 $53 一 TB 算，是 $1 到 $13。B2 的密钥要选 Read and Write。机器没了，换一台用同样的命令接着跑。只有 `run_rl.sh` 能这样。
- **Stop 不等于暂停**：显卡会放给别人，可能再也开不回来，硬盘还在收费。
- **Destroy 才完全不收费**，但里面的东西也没了，先把要留的拷走。它不会自己关机，训练完要记得去点。余额用完，机器会停，数据也可能被删。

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

机器要有 A100 80GB、NVIDIA 驱动 570 或更新、Docker 和 NVIDIA Container Toolkit。先启动，再进去：

```bash
docker run -d --name mars --gpus device=0 --shm-size=16g -v /data/storage:/storage -v /data/notebooks:/notebooks -v /data/tmp:/tmp --env-file keys.env ghcr.io/sanqiang/mars-train:latest
```

```bash
docker exec -it mars bash
```

- **三个文件夹**：`/data/storage` 放数据和断点，`/data/notebooks` 放代码和日志，`/data/tmp` 放下载的模型。都在容器外面，删掉容器也不会丢。裁判 SFT 要求 `/data/tmp` 有约 115 GB 空位。
- **密钥**：自己写一个 `keys.env`，一行一个，例如 `WANDB_API_KEY=……`、`OPENAI_API_KEY=……`。裁判 SFT 不需要 OpenAI 的密钥。这个文件别上传到任何地方。
- **离开**：输入 `exit`，训练继续跑。`docker stop mars` 才会停下，断点还在。
- **要 Jupyter**：在第一条命令里加 `-p 8888:8888`，末尾再加 `train-jupyter`。地址和口令用 `docker logs mars` 看。
- **显卡只给一块**：给两块以上，训练脚本会出错。

## 进去以后

| 命令 | 做什么 |
|---|---|
| `train-check` | 查环境、显卡、硬盘、数据、断点、密钥，看还缺什么。有显卡时会真的算一小段。不花钱 |
| `train-data` | 从你的 B2 把 RL 训练的会议数据和关键事实清单下载到 `/storage`，已经有的不再下载 |
| `train-data rollouts` | 从你的 W&B 下载 v2r1 的旧摘要和评分（438 MB）。DPO 等用 `run_offline.sh` 的算法才要 |
| `train-data model` | 从你的 B2 下载 v2r1 最好的模型。想接着它往下训练时才要 |
| `bash /notebooks/judge_data/start_sft.sh` | 启动裁判 SFT，有断点就接着跑。加 `--status` 看进度 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo --check` | 只检查 GRPO 的数据和设置，不花钱 |
| `RL_MAX_STEPS=10 RL_RUN_SUFFIX=-trial bash /notebooks/rl/meeting/run_rl.sh grpo` | 先试 10 步。裁判 Luna 按次收费，约 $0.7 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo` | 完整的 420 步，约 $30。换成别的算法名字，就训练别的算法 |

`/notebooks` 里已经有的文件，镜像不会去动。所以改过的代码不会丢，但换了新镜像也不会自动更新：想用新镜像里的代码，先把旧文件夹改名，再运行 `train-prepare`。

## 改了代码，重新做镜像

1. 运行 `python3 组装.py`，它把配方和最新的代码放进 `repo/`，并检查里面没有密钥。
2. 把 `repo/` 里有变化的文件传到 GitHub 仓库。
3. 在 GitHub 上点 Actions → 打包训练镜像 → Run workflow。做好以后，`latest` 就是新镜像，另外还有一个带日期的标签。

仓库和镜像都是公开的，所以密钥、会议内容、用它们训练出来的模型，都不要放进来。

## 检查过什么

打包时自动检查，有一项不过就不会发布：

- 每个包的版本和文件指纹，能不能加载，编译器能不能用。
- 断网时，两种训练的准备脚本都能走完，不用再装任何东西。
- RL 代码的全部单元测试，再用很小的假模型把 `train_rl.py` 从头训练一遍。
- 裁判 SFT 读数据、分词、排训练计划、算验证分数。
- JupyterLab 用 Paperspace 的启动命令能打开。
- 装作 vast.ai 开一次机：Jupyter 和 SSH 都能进，密钥、代码、两套训练环境都在。
- 在 notebook 里能用两套训练环境。
- `train-data` 能把东西原样拿回来（用的是假的 B2 和 W&B）。

**还没试过的：**

- 真正的显卡训练。GitHub 的机器没有显卡，第一次在 A100 上用时，先运行 `train-check`。
- 真的在 vast.ai 和 Paperspace 上开机，从真的 B2 和 W&B 下载。上面的填法来自它们的官方文档和公开的网页程序。
