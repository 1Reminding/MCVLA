#!/usr/bin/env bash
# 建立 RL 训练用的 Python 环境：以 V2A 的 v2a-openha（torch 2.6 + vllm 0.8.5 + minestudio）为基础，
# 用 --system-site-packages 的 venv 叠加 verl 需要的额外依赖。只写入 MCVLA/.venv-rl，不修改 V2A 的环境。
set -euo pipefail
ROOT=/mnt/liyang/xingqinghua/MCVLA
BASE_PY=/mnt/liyang/xingqinghua/V2A/.conda/envs/v2a-openha/bin/python
VENV=$ROOT/.venv-rl
MTRL=$ROOT/third_party/GROW/third_party/OpenHA/CrossAgent/MTRL
# 服务器的 pip 配置里有一个无法解析的 NGC 附加源：忽略配置文件，只用 PyPI
export PIP_CONFIG_FILE=/dev/null
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -x "$VENV/bin/python" ]; then
  "$BASE_PY" -m venv --system-site-packages "$VENV"
fi
P="$VENV/bin/pip"
"$P" install -q "ray[default]==2.43.0"  # ray 2.59 需要的 opentelemetry 与 vllm 0.8.5 冲突，节点启动超时
"$P" install -q "transformers==4.51.1" "tensordict<=0.6.2" hydra-core codetiming torchdata liger-kernel \
    "qwen-vl-utils[decord]" pylatexenc dill pybind11 "pyarrow>=19.0.0"
ABI=$("$VENV/bin/python" -c "import torch;print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
FA=https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abi${ABI}-cp310-cp310-linux_x86_64.whl
"$P" install -q "$FA"
# deepspeed 0.16.3（基础环境自带）在没有 GPU 的 Ray 进程里导入会因 triton 报「0 active drivers」；0.16.7 已修复
DS_BUILD_OPS=0 "$P" install -q --no-deps "deepspeed==0.16.7"
"$P" install -q --no-deps -e "$MTRL"
"$VENV/bin/python" - <<'EOF'
import torch, vllm, transformers, verl, flash_attn, ray, hydra, tensordict, minestudio
print("torch", torch.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__,
      "flash_attn", flash_attn.__version__, "ray", ray.__version__, "tensordict", tensordict.__version__)
print("verl from", verl.__file__)
EOF
echo SETUP_OK
