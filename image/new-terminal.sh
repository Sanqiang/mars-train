# 每个新开的 bash 终端都会读这个文件（由 /etc/bash.bashrc 调用），训练环境的 notebook 启动时也读。
train-prepare -q
export LANG=${LANG:-C.UTF-8}
# 启动容器时给的密钥，有的平台（vast.ai）只交给 1 号进程，Jupyter 和 SSH 的终端里看不到。从那里拿过来，已经有的不动，也不显示。
if [ -r /proc/1/environ ]; then
  while IFS= read -r -d '' _pair; do
    _name=${_pair%%=*}
    case $_name in
      WANDB_API_KEY|WANDB_PROJECT|WANDB_ENTITY|USE_WANDB|OPENAI_API_KEY|HF_TOKEN|B2_BUCKET|B2_ENDPOINT|B2_KEY_ID|B2_APPLICATION_KEY)
        [ -n "${!_name:-}" ] || export "$_pair" ;;
    esac
  done < /proc/1/environ
  unset _pair _name
fi
