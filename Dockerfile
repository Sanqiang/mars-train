# 训练镜像：裁判 SFT（Qwen3.8-27B LoRA）和 GRPO 等 RL 算法（Qwen3.5-2B 会议摘要）各一套 Python 环境，加上训练代码。
# 里面没有密钥、会议数据和模型权重。每个包都是当初训练时用的那个版本，并核对指纹（env/*.txt，由 锁定版本.py 生成）。
# 做镜像：docker build -t mars-train .        怎么用：README.md

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

# 和 Paperspace 的 notebook 一样是 Ubuntu 22.04。torch 自带 CUDA 12.8 的库，所以不用再装 CUDA。显卡驱动由机器提供。
FROM ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
ENV LANG=C.UTF-8 SHELL=/bin/bash TERMINFO_DIRS=/etc/terminfo:/lib/terminfo:/usr/share/terminfo

# build-essential：Triton 第一次用显卡时要在机器上编译一小段 C 代码。其余是训练脚本和日常要用的小工具。
# SSH 服务只放安装包，用到时才装（image/train-ssh）：装在镜像里的话，每台机器的主机密钥都一样，而镜像是公开的。
RUN export DEBIAN_FRONTEND=noninteractive; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      bc build-essential ca-certificates curl git jq less nano openssh-client procps rsync tini tmux tzdata unzip wget xz-utils zip; \
    mkdir -p /opt/ssh; apt-get install -y --no-install-recommends --download-only openssh-server; mv /var/cache/apt/archives/*.deb /opt/ssh/; \
    rm -rf /var/lib/apt/lists/*

# Python 3.11.7，和两次训练用的是同一个版本
COPY --from=uv /uv /uvx /usr/local/bin/
ARG UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_INSTALL_BIN=0 UV_LINK_MODE=hardlink UV_CACHE_DIR=/opt/uv-cache UV_HTTP_TIMEOUT=300
RUN uv python install 3.11.7; \
    python=$(echo /opt/python/cpython-3.11.7-*/bin/python3.11); \
    ln -s "$python" /usr/local/bin/python3; ln -s "$python" /usr/local/bin/python; \
    for env in grpo judge-sft jupyter; do uv venv --python "$python" /opt/venvs/$env; done

# 两套环境里相同的包装两遍，但硬盘上只存一份（硬链接）：所以两遍必须写在同一层里，装完就删掉安装缓存。
# 分成几层，是为了拉镜像时能同时下载。
COPY env/1-nvidia.txt /opt/env/
RUN for env in grpo judge-sft; do uv pip install --python /opt/venvs/$env/bin/python --no-deps --require-hashes --only-binary :all: -r /opt/env/1-nvidia.txt; done; rm -rf /opt/uv-cache
COPY env/2-nvidia.txt /opt/env/
RUN for env in grpo judge-sft; do uv pip install --python /opt/venvs/$env/bin/python --no-deps --require-hashes --only-binary :all: -r /opt/env/2-nvidia.txt; done; rm -rf /opt/uv-cache
COPY env/3-torch.txt /opt/env/
RUN for env in grpo judge-sft; do uv pip install --python /opt/venvs/$env/bin/python --no-deps --require-hashes --only-binary :all: -r /opt/env/3-torch.txt; done; rm -rf /opt/uv-cache

# causal-conv1d 用作者编译好的文件：Paperspace 上 pip 自动下载的也是它
COPY env/4-common.txt env/5-grpo.txt env/5-judge-sft.txt /opt/env/
RUN wheel=/opt/causal_conv1d-1.7.0-cp311-cp311-linux_x86_64.whl; \
    curl -fsSL --retry 5 -o $wheel 'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu12torch2.10cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'; \
    echo "b872d04d98c80856fd897660eac7129cc2ab51db9694530ce0cd24e1b57200fe  $wheel" | sha256sum -c -; \
    for env in grpo judge-sft; do \
      uv pip install --python /opt/venvs/$env/bin/python --no-deps --require-hashes --only-binary :all: -r /opt/env/4-common.txt -r /opt/env/5-$env.txt; \
      uv pip install --python /opt/venvs/$env/bin/python --no-deps $wheel; \
      uv pip check --python /opt/venvs/$env/bin/python; \
    done; \
    rm -rf /opt/uv-cache $wheel

# JupyterLab 单独一套环境，不碰训练的两套。
# vast.ai 用 Jupyter 方式开机时，会用 PATH 里的第一个 pip 装一遍 Jupyter，再从 PATH 里启动它。所以这套环境排在 PATH 最前面，
# 要装的包也都先装好：那时就没有东西可装，更不会动到训练环境。名单来自 vast.ai 自己的 tools/convert-non-vast-image.sh。
RUN uv pip install --python /opt/venvs/jupyter/bin/python --exclude-newer 2026-12-28 \
      pip jupyter jupyterlab notebook tornado bash_kernel ipython ipywidgets widgetsnbextension jupyter_http_over_ws; \
    ln -s /opt/venvs/jupyter/bin/jupyter /opt/venvs/jupyter/bin/jupyter-lab /opt/venvs/jupyter/bin/jupyter-notebook /usr/local/bin/; \
    sed -i 's/"display_name": "[^"]*"/"display_name": "Python 3（没有 torch）"/' /opt/venvs/jupyter/share/jupyter/kernels/python3/kernel.json; \
    rm -rf /opt/uv-cache
ENV PATH=/opt/venvs/jupyter/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# RTX PRO 6000 要用更新的 Triton：上面装的 3.6.0 对它来说太旧，可能悄悄算错。A100 仍然用训练时的 3.6.0。
# 所以这里只放安装包，开机时看到是哪种显卡再换（image/train-prepare），启动脚本也会找到这里来。两套环境要的版本不同，原因见 锁定版本.py
COPY env/6-blackwell-grpo.txt env/6-blackwell-judge-sft.txt /opt/env/
RUN for env in grpo judge-sft; do \
      pip download --no-deps --require-hashes --only-binary :all: --no-cache-dir --progress-bar off -d /opt/blackwell/$env -r /opt/env/6-blackwell-$env.txt; \
    done

# 先把 Python 文件编译好：不然每次开新机器，第一次加载都要多等
RUN for env in grpo judge-sft jupyter; do /opt/venvs/$env/bin/python -m compileall -q -j 0 /opt/venvs/$env/lib/python3.11/site-packages > /dev/null || true; done

COPY image/check_env.py image/new-terminal.sh /opt/image/
COPY --chmod=755 image/train-prepare image/train-entrypoint image/train-check image/train-data image/train-pack image/train-jupyter image/train-ssh image/train-kernel /usr/local/bin/
COPY --chmod=755 image/onstart.sh /root/
COPY image/kernel-grpo.json /opt/venvs/jupyter/share/jupyter/kernels/grpo/kernel.json
COPY image/kernel-judge-sft.json /opt/venvs/jupyter/share/jupyter/kernels/judge-sft/kernel.json
COPY code/ /opt/code/
# 打开终端时也放好路径和代码：vast.ai 和 Paperspace 会跳过下面的 ENTRYPOINT，clore.ai 不会
# SSH 登录时，上面 ENV 里的 LANG 不会带过去，tmux 就把中文显示成下划线，所以写进 /etc/environment
RUN train-prepare; rm -f /tmp/.train-prepare.lock; echo '. /opt/image/new-terminal.sh' >> /etc/bash.bashrc; printf '\nLANG=C.UTF-8\n' >> /etc/environment

# 换回 Docker 默认的 shell：vast.ai 会在这个镜像上接着运行它自己的命令，上面那种一出错就停的写法会一起传给它
SHELL ["/bin/sh", "-c"]
ARG REVISION=local
LABEL org.opencontainers.image.title="mars-train" org.opencontainers.image.revision="$REVISION"
WORKDIR /notebooks
EXPOSE 8888
ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/usr/local/bin/train-entrypoint"]
CMD []
