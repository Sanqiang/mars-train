# 在 vast.ai 上用

先充值（Billing → Add Credit），再验证邮箱，不然租不了。

## 1. 填密钥

左边菜单点 **Settings**，展开 **Environment Variables**，填完点 **Save Edits**。以后每台机器的终端和 notebook 里都有。不要写进模板。

| 名字 | 用在哪 |
|---|---|
| `WANDB_API_KEY` | 画曲线 |
| `OPENAI_API_KEY` | GRPO 的裁判 Luna，按次收费。裁判 SFT 不用 |
| `B2_BUCKET`、`B2_ENDPOINT`、`B2_KEY_ID`、`B2_APPLICATION_KEY` | 用 `train-data` 下载会议数据。在 B2 新建一个只能进这一个桶、Read Only 的密钥。`B2_ENDPOINT` 形如 `s3.us-west-004.backblazeb2.com` |

## 2. 建一个模板

左边菜单点 **Templates** → New，照着填，再点 **Create & Use**：它会带着这个模板跳到选机器的页面。

| 栏目 | 填什么 |
|---|---|
| Template Name | 随便起 |
| Image Path:Tag | `ghcr.io/sanqiang/mars-train:标签`。标签用[这一页](https://github.com/Sanqiang/mars-train/pkgs/container/mars-train)最新的、带日期的那个。别用 `latest`：机器上可能留着旧的 |
| Docker Options | `-e JUPYTER_DIR=/` |
| Select Launch Mode | Jupyter-python notebook + SSH，再去掉 Jupyter direct HTTPS 的勾 |
| Disk Space | 200 GB。开机以后不能再改。只跑一次 GRPO，100 GB 也够 |

- 去掉那个勾，网页就走 vast.ai 的中转，传大文件慢一些。不去掉的话，Mac 要先[装它的证书](https://docs.vast.ai/guides/instances/connect/jupyter)，不然浏览器打不开。
- 页面上要是有 Registry、Tag 两栏，那是新版：到 Settings → Early Access 关掉 Template editor，再回来。

## 3. 选机器，点 Rent

| 看哪里 | 选什么 |
|---|---|
| 显卡 | 1 块 A100 80GB（SXM4、PCIE 都行）或 RTX PRO 6000 |
| CUDA | 12.8 或更新 |
| 内存 | 90 GB 以上 |
| 硬盘速度 | 1000 MB/s 以上。慢的机械硬盘存断点时会卡住 |
| Max Duration（最长能租多久） | 3 天以上。到期会停机，再过 48 小时可能被删 |
| 流量价：鼠标停在价格上，看 Internet | 越低越好。有的每 TB $3，有的 $50 |
| 地点 | 训练 GRPO 要选 [OpenAI 开放的国家](https://developers.openai.com/api/docs/supported-countries)，不然裁判 Luna 会拒绝（错误 403） |
| Secure Cloud | 正规机房，更安全，也贵一些。机器是别人的，上面会有你的密钥和会议数据 |

**要多少钱**：一次完整的 GRPO 在 A100 上要 16 到 18 小时。A100 80GB 加 200 GB 硬盘，2026-12-29 每小时 $0.74 到 $2.00，就是 $12 到 $36；裁判 Luna 另付 OpenAI 约 $30。要一次充够：余额用完，机器会停，数据也可能被删。

每换一台机器，都要先下载约 6.6 GB 的镜像，要等 10 分钟到 1 小时，这段时间不收显卡的钱。

## 4. 开始训练

点机器卡片上的 **Open**，右上角 New → Terminal。代码已经在 `/notebooks` 里。

1. `train-check`：看这台机器行不行，还缺什么。RTX PRO 6000 上第一次要几分钟。
2. `train-data`：下载 RL 训练的会议数据和关键事实清单。每台新机器做一次。
3. 开始训练，命令见[首页的“进去以后”](../README.md#进去以后)。

关掉网页，训练照样跑。回来看：点 Open，在 Running 那一页点开原来的终端。

## 5. 拿走结果，退掉机器

1. `train-pack`：看有哪些训练。再运行 `train-pack 名字`，把它最好的模型打成一个文件（2B 约 4 GB）。
2. 在 Jupyter 的文件列表里点进 `storage`，下载那个 `.tar` 文件。
3. 点 **Destroy**（垃圾桶图标）。这才完全不收费，机器上的东西也全没了。它不会自己关机。

**Stop**（方块图标）不等于暂停：显卡会放给别人，可能再也开不回来，硬盘还在收费。

## 怕机器中途没了

断点默认只存在这台机器上，因为往外传要付流量费。用 `run_rl.sh` 训练时，可以改成存到 B2：

- **怎么开**：第一次启动就在命令前面加 `RL_B2=1`，以后接着跑也要加。B2 的密钥要选 Read and Write。
- **要多少钱**：420 步约传 240 GB，在 vast.ai 上是 $1 到 $13。
- **换了机器**：先运行 `train-data`，再用同样的命令接着跑。
- **训练完**：模型只在 B2 里。先运行 `train-data model baseline-mixed-grpo` 拿回来，再 `train-pack`。
- **不行的**：裁判 SFT、DPO、OPD，还有 `rlhf`（它的奖励模型只在原来那台机器上）。
