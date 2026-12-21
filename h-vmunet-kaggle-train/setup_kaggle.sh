#!/usr/bin/env bash
# 在 Kaggle Notebook 中安装 H-vmunet 训练所需依赖（mamba_ssm / causal_conv1d）。
# 用法（Notebook 单元格，代码已从 GitHub 拉到 /kaggle/working/hvmunet_code）:
#   !bash /kaggle/working/hvmunet_code/h-vmunet-kaggle-train/setup_kaggle.sh
#
# 策略:
#   1) 优先从 GitHub Releases 查找与当前 Python/torch/CUDA/cxx11abi 匹配的官方预编译 wheel
#      （无需编译，通常 1-2 分钟完成）；
#   2) 找不到匹配 wheel 时回退到源码编译，显示编译进度，并限制只编译当前 GPU 架构
#      （T4 = 7.5），避免长时间静默编译。
#
# 要求: Settings 中 Accelerator 选择 "GPU T4 x2"（mamba_ssm 不支持 P100 的 sm60），
#       Internet 打开。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[1/4] 环境信息"
python - <<'PY'
import sys, torch
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "| torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0),
          "| capability:", torch.cuda.get_device_capability(0))
    print("cxx11 ABI:", bool(torch._C._GLIBCXX_USE_CXX11_ABI))
try:
    import triton
    print("triton:", triton.__version__)
except Exception as e:
    print("triton 未安装:", e)
PY

if python -c "from mamba_ssm.ops.selective_scan_interface import selective_scan_fn" >/dev/null 2>&1; then
    echo "mamba_ssm 已可用，跳过安装。"
    exit 0
fi

if [ -d /usr/local/cuda ]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export PATH="$CUDA_HOME/bin:$PATH"
fi

echo
echo "[2/4] 安装基础依赖 (timm einops ninja) ..."
python -m pip install timm einops ninja

echo
echo "[3/4] 查找并安装预编译 wheel（无需编译，通常 1-2 分钟）..."
if python "$SCRIPT_DIR/install_mamba_wheels.py"; then
    echo
    echo "[4/4] 预编译 wheel 安装并验证成功，环境准备完成。"
    exit 0
fi

echo
echo "[3/4] 未找到匹配的预编译 wheel，回退到源码编译（会显示进度，可能需要 5-20 分钟）..."
ARCH="$(python -c 'import torch; c=torch.cuda.get_device_capability(0); print(f"{c[0]}.{c[1]}")')"
export TORCH_CUDA_ARCH_LIST="$ARCH"
export MAX_JOBS="${MAX_JOBS:-2}"
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST  MAX_JOBS=$MAX_JOBS"
python -m pip install -v --no-build-isolation --no-deps causal-conv1d mamba-ssm

echo
echo "[4/4] 验证 selective_scan_fn ..."
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA 不可用：请在 Notebook Settings 里选择 GPU T4 x2，并打开 Internet。")
cap = torch.cuda.get_device_capability(0)
if cap[0] < 7:
    raise SystemExit(
        f"当前 GPU 计算能力 {cap} 过低：mamba_ssm 需要 sm70+，请改用 GPU T4 x2（不要选 P100）。"
    )
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
print("selective_scan_fn OK:", selective_scan_fn)
PY

echo "环境准备完成。"
