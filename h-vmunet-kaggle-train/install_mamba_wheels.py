#!/usr/bin/env python3
"""自动匹配并安装 mamba_ssm（及可选的 causal_conv1d）预编译 wheel。

PyPI 上的 mamba-ssm / causal-conv1d 只有源码包，直接 pip install 会在本机用 nvcc
编译 CUDA 扩展，在 Kaggle（4 核 CPU）上可能非常耗时且默认没有进度输出。
本脚本根据当前环境的 Python / PyTorch / CUDA / cxx11 ABI / 平台，从官方 GitHub
Releases 中查找匹配的预编译 wheel 并直接安装（通常 1-2 分钟）。
找不到匹配 wheel 时返回非零退出码，由 setup_kaggle.sh 回退到源码编译。

用法:
    python install_mamba_wheels.py            # 查找、安装并验证
    python install_mamba_wheels.py --dry-run  # 只打印匹配结果，不安装
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
import urllib.request

MAMBA_REPO = "state-spaces/mamba"
CAUSAL_REPO = "Dao-AILab/causal-conv1d"


def detect_env():
    import torch

    ver = torch.__version__.split("+")[0]
    parts = ver.split(".")
    torch_mm = f"{parts[0]}.{parts[1]}"
    cuda = torch.version.cuda
    if cuda is None:
        raise RuntimeError(
            "当前 PyTorch 不是 CUDA 版本，无法使用 mamba_ssm 的 CUDA 扩展。"
            "请在 Kaggle Notebook Settings 选择 GPU T4 x2 并重启会话。"
        )
    cuda_parts = cuda.split(".")
    cuda_major = cuda_parts[0]  # 例如 "12"
    cuda_compact = (cuda_parts[0] + cuda_parts[1]) if len(cuda_parts) > 1 else cuda_parts[0]  # 例如 "124"
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    try:
        cxx11 = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
    except Exception:
        cxx11 = True
    return {
        "torch_version": torch.__version__,
        "torch_mm": torch_mm,
        "cuda": cuda,
        "cuda_tokens": [f"cu{cuda_major}", f"cu{cuda_compact}"],
        "py_tag": py_tag,
        "abi_tag": "TRUE" if cxx11 else "FALSE",
    }


def fetch_releases(repo, per_page=20):
    url = f"https://api.github.com/repos/{repo}/releases?per_page={per_page}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "hvmunet-kaggle-setup",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def find_matching_wheels(repo, prefix, env, per_page=20):
    """查找文件名匹配当前 Python / torch / CUDA / cxx11abi 的预编译 wheel。"""
    releases = fetch_releases(repo, per_page)
    matches = []
    for rel in releases:
        for asset in rel.get("assets", []):
            name = asset.get("name", "")
            if not name.startswith(prefix) or not name.endswith(".whl"):
                continue
            if "linux_x86_64" not in name:
                continue
            if f"torch{env['torch_mm']}" not in name:
                continue
            if f"cxx11abi{env['abi_tag']}" not in name:
                continue
            if f"-{env['py_tag']}-{env['py_tag']}-" not in name:
                continue
            m = re.search(r"\+cu([A-Za-z0-9]+?)torch", name)
            if not m:
                continue
            if f"cu{m.group(1)}" not in env["cuda_tokens"]:
                continue
            matches.append({
                "tag": rel.get("tag_name"),
                "name": name,
                "url": asset.get("browser_download_url"),
            })
    return matches


def pick_preferred(matches, preferred_tokens):
    """优先选择精确的 CUDA 版本 token（如 cu124），其次兼容 token（如 cu12）。"""
    def score(item):
        for i, tok in enumerate(preferred_tokens):
            if f"+{tok}torch" in item["name"]:
                return i
        return len(preferred_tokens)

    return sorted(matches, key=score)[0] if matches else None


def pip_install_wheel(url):
    cmd = [sys.executable, "-m", "pip", "install", "--no-deps", url]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


VERIFY_CODE = r'''
import torch
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
print("selective_scan_fn:", selective_scan_fn)
if torch.cuda.is_available():
    B, K, D, N, L = 1, 4, 4, 8, 16
    dev = "cuda"
    u = torch.randn(B, K * D, L, device=dev)
    delta = torch.rand(B, K * D, L, device=dev) * 0.1
    A = -torch.rand(K * D, N, device=dev)
    Bs = torch.randn(B, K, N, L, device=dev)
    Cs = torch.randn(B, K, N, L, device=dev)
    Ds = torch.ones(K * D, device=dev)
    bias = torch.zeros(K * D, device=dev)
    y = selective_scan_fn(u, delta, A, Bs, Cs, Ds, z=None, delta_bias=bias,
                          delta_softplus=True, return_last_state=False)
    print("selective_scan_fn GPU smoke test OK:", tuple(y.shape), y.dtype)
'''


def verify_install():
    print("\n验证 selective_scan_fn 是否可用...", flush=True)
    r = subprocess.run([sys.executable, "-c", VERIFY_CODE])
    return r.returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="只打印匹配结果，不安装")
    args = parser.parse_args()

    env = detect_env()
    print("检测到环境:", env, flush=True)

    if not args.dry_run and importlib.util.find_spec("mamba_ssm") is not None:
        if verify_install():
            print("mamba_ssm 已可正常使用，无需重新安装。")
            return 0

    try:
        print(f"\n查询 {MAMBA_REPO} Releases ...", flush=True)
        mamba_matches = find_matching_wheels(MAMBA_REPO, "mamba_ssm-", env)
        causal_matches = []
        try:
            print(f"查询 {CAUSAL_REPO} Releases ...", flush=True)
            causal_matches = find_matching_wheels(CAUSAL_REPO, "causal_conv1d-", env)
        except Exception as e:
            print("[警告] 查询 causal_conv1d 失败（它是可选依赖，不影响 selective_scan_fn）:", e)
    except Exception as e:
        print(f"[警告] 查询 GitHub Releases 失败: {e}")
        return 2

    print(f"匹配结果: mamba_ssm {len(mamba_matches)} 个, causal_conv1d {len(causal_matches)} 个")
    preferred = [f"cu{env['cuda'].replace('.', '')}", f"cu{env['cuda'].split('.')[0]}"]
    mamba = pick_preferred(mamba_matches, preferred)
    causal = pick_preferred(causal_matches, preferred)
    if mamba:
        print(f"  mamba_ssm     -> {mamba['tag']}: {mamba['name']}")
    if causal:
        print(f"  causal_conv1d -> {causal['tag']}: {causal['name']}")
    if not mamba:
        print("未找到与当前环境匹配的 mamba_ssm 预编译 wheel。")
        return 3
    if args.dry_run:
        return 0

    if causal:
        try:
            pip_install_wheel(causal["url"])
        except Exception as e:
            print("[警告] causal_conv1d 安装失败（可选依赖，继续安装 mamba_ssm）:", e)
    pip_install_wheel(mamba["url"])

    if verify_install():
        print("\n预编译 wheel 安装并验证成功。")
        return 0
    print("\n安装完成但验证失败，请查看上面的错误信息。")
    return 4


if __name__ == "__main__":
    sys.exit(main())
