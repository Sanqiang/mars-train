# 在 clore.ai 上用

clore.ai 是出租显卡的市场，机主大多是个人和小机房。它只负责把镜像启动起来，SSH 和 Jupyter 由镜像自己开：看到你填的口令就会开。

## 1. 选机器

在 [Marketplace](https://clore.ai/marketplace) 里按显卡筛选，挑好了点 **Rent**。

| 看哪里 | 选什么 |
|---|---|
| 显卡 | 1 块 RTX PRO 6000 或 A100 80GB。一台机器有几块的，看有没有 **N/M GPUs free** 的标志：有就能只租 1 块 |
| 硬盘 | 空位 200 GB 以上 |
| 内存 | 90 GB 以上 |
| CUDA | 12.8 或更新 |
| 下载速度 | 500 Mbps 以上。裁判 SFT 的模型有 56 GB，100 Mbps 要下 75 分钟 |
| Max rental duration（最长能租多久） | 3 天以上；不够就在付款那一步勾上自动续租 |
| 地点 | 训练 GRPO 要选 [OpenAI 开放的国家](https://developers.openai.com/api/docs/supported-countries)，例如不能选俄罗斯，不然裁判 Luna 会拒绝（错误 403） |

2026-12-29 看到的价钱：RTX PRO 6000 大多每小时 $0.8 到 $1.1。A100 80GB 很少。

## 2. 填租用表

| 栏目 | 填什么 |
|---|---|
| 镜像 | 选 Custom Docker image，填 `ghcr.io/sanqiang/mars-train:标签`。标签用[这一页](https://github.com/Sanqiang/mars-train/pkgs/container/mars-train)最新的、带日期的那个 |
| SSH auto-install entrypoint | 不勾。勾了也能用，只是开机要多等几分钟 |
| Port forwarding | `8888`，选 HTTP。想用 SSH，再加 `22`，选 TCP |
| Environment variables | `JUPYTER_TOKEN` = 自己编的口令，32 位以内，只用字母和数字。想用 SSH，再加 `SSH_KEY` = 你的公钥（`~/.ssh/id_ed25519.pub` 那一行） |
| Startup script、Docker registry authentication | 空着 |
| 租法 | On-Demand。别选 Spot：别人出价更高，机器就归别人，上面的东西也没了 |

**密钥别填在这张表里**，机主能看到。训练脚本会在终端里问你，粘贴时不显示，也不保存。给这里用的密钥最好单独建：OpenAI 的设一个花费上限，B2 的只能进一个桶、Read Only。

## 3. 开始训练

在 **My Orders** 里点开这个订单，`Web:` 后面的网址就是 Jupyter，输入你编的口令，再开一个 Terminal。镜像约 6.6 GB，刚租好要等几分钟到几十分钟才打得开。代码已经在 `/notebooks` 里。

1. `train-check`：看这台机器行不行，还缺什么。RTX PRO 6000 上第一次要几分钟。
2. `train-data`：下载 RL 训练的会议数据和关键事实清单。它会问 B2 的四项设置。
3. 开始训练，命令见[首页的“进去以后”](../README.md#进去以后)。

关掉网页，训练照样跑。回来看：打开同一个网址，左边的 Running 里有原来的终端。

## 4. 拿走结果，退掉机器

1. `train-pack`：看有哪些训练。再运行 `train-pack 名字`，把它最好的模型打成一个文件（2B 约 4 GB）。
2. 在 Jupyter 左边的文件列表里，点上面的文件夹图标回到最上层，点进 `storage`，右键那个 `.tar` 文件 → Download。
3. 在 My Orders 里取消订单。

- 按分钟收费，不能暂停。取消、到期、余额用完，机器上的东西都会没掉，所以先把模型拿走。
- 怕机器中途没了，可以把断点存到 B2，做法见 [vast.md 的最后一节](vast.md#怕机器中途没了)。B2 的四项设置要先在那个终端里 `export`。
- 它的[收费说明](https://docs.clore.ai/for-renters/fee-structure)里没有流量费。但很多机器往外传得慢：40 Mbps 传 4 GB 要 13 分钟。
