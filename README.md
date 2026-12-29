# 训练镜像 mars-train

一个 Docker 镜像，装好了你现在两种训练的环境和代码。换一台有 A100 80GB 的机器，拉下来就能训练，不用再花 10 到 15 分钟装包。

| 训练 | 环境 | 代码在容器里的位置 | 怎么启动 |
|---|---|---|---|
| 裁判 SFT（Qwen3.8-27B LoRA） | `/tmp/judge-sft` | `/notebooks/judge_data` | `bash /notebooks/judge_data/start_sft.sh` |
| GRPO 和其他 RL 算法（Qwen3.5-2B 写会议摘要） | `/tmp/mixed-grpo` | `/notebooks/rl/meeting` | `bash /notebooks/rl/meeting/run_rl.sh grpo` |

- **版本和当初一样**：Python 3.11.7、torch 2.10.0（CUDA 12.8）、vLLM 0.19.1、transformers 5.27.1。两套环境的 197 和 199 个包，和 W&B 记下的那两次训练逐个对过，没有差别。
- **两套环境为什么分开**：27B 必须用 flash-linear-attention 0.6.0，GRPO 用的是 0.6.1。
- **命令和路径都没变**，和 Paperspace 上一样。`rl` 就是 `RL算法` 文件夹，`run_rl.sh grpo` 的默认设置就是 v2r1。

## 镜像里没有什么

| 没有 | 从哪来 |
|---|---|
| 密钥 | 启动时给（下面有例子），或者在终端里按提示粘贴。镜像和 GitHub 仓库里都不放 |
| 会议数据、关键事实清单、训练断点 | `/storage`。在 Paperspace 上是现成的；换到别的机器，要先把这些文件拷过去 |
| 模型权重 | 第一次启动时自动从 Hugging Face 下载，版本固定：2B 约 5 GB，27B 约 56 GB |

## 在 Paperspace 上用

新建 notebook 时选 Start from Scratch，机器选 Free-A100-80G，设成 Private，再打开 **Advanced options**，在 Container 那一栏填：

| 栏目 | 填什么 |
|---|---|
| Container Name | `你的DockerHub用户名/mars-train:标签` |
| Registry Username | 你的 Docker Hub 用户名 |
| Registry Password | Docker Hub 的访问令牌（只读的就行） |
| Command | 下面这一行 |

```
jupyter lab --allow-root --ip=0.0.0.0 --no-browser --ServerApp.trust_xheaders=True --ServerApp.disable_check_xsrf=False --ServerApp.allow_remote_access=True --ServerApp.allow_origin='*' --ServerApp.allow_credentials=True
```

打开一个终端，代码会自动放进 `/notebooks`。先运行 `train-check`，它会告诉你还缺什么。

## 在别的机器上用

机器要有 A100 80GB、NVIDIA 驱动 570 或更新、Docker 和 NVIDIA Container Toolkit。

```bash
docker run --gpus all --shm-size=16g -it -v /data/storage:/storage -v /data/models:/tmp/models --env-file keys.env 你的DockerHub用户名/mars-train:标签
```

- `/data/storage` 换成放数据和断点的文件夹。裁判 SFT 还要在容器里留约 60 GB，用来合并每次验证的模型。
- `keys.env` 自己写，一行一个，例如 `WANDB_API_KEY=……`、`OPENAI_API_KEY=……`。裁判 SFT 不需要 OpenAI 的密钥。这个文件别上传到任何地方。

## 进去以后

| 命令 | 做什么 |
|---|---|
| `train-check` | 查环境、显卡、硬盘、数据、断点、密钥，缺什么一目了然。不花钱 |
| `bash /notebooks/judge_data/start_sft.sh` | 启动裁判 SFT，有断点就接着跑。加 `--status` 看进度 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo --check` | 只检查 GRPO 的数据和设置，不花钱 |
| `bash /notebooks/rl/meeting/run_rl.sh grpo` | 启动 GRPO。裁判 Luna 按次收费，跑满 420 步约 $30 |

`/notebooks` 里已经有的文件，镜像不会去动。所以在机器上改过的代码不会丢，但换了新镜像也不会自动更新：想用新镜像里的代码，先把旧文件夹改名，再运行 `train-prepare`。

## 改了代码，重新做镜像

1. 在这台 Mac 上运行 `python3 组装.py`，它把配方和最新的代码放进 `repo/`，并检查里面没有密钥。
2. 把 `repo/` 里有变化的文件传到 GitHub 仓库。
3. 在 GitHub 上点 Actions → 打包训练镜像 → Run workflow。约半小时后，新镜像会出现在 Docker Hub，标签是日期加代码编号。

仓库要填两样东西（Settings → Secrets and variables → Actions）：Variables 里的 `DOCKERHUB_USERNAME`，Secrets 里的 `DOCKERHUB_TOKEN`。镜像里有训练代码，所以上传前会先确认 Docker Hub 上的仓库是私有的，不是就停下。

## 检查过什么

打包时自动检查，有一项不过就不上传：

- 每个包的版本和文件指纹，能不能加载，编译器能不能用。
- 断网时，两种训练的准备脚本都能走完，不用再装任何东西。
- RL 代码的全部单元测试，再用很小的假模型把 `train_rl.py` 从头训练一遍。
- 裁判 SFT 读数据、分词、排训练计划、算验证分数。
- JupyterLab 用 Paperspace 的启动命令能打开。

**没有检查过：真正的显卡训练。** GitHub 的机器没有显卡。第一次在 A100 上用时，先运行 `train-check`，它会真的算一遍。
