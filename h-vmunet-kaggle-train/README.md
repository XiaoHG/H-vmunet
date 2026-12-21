# H-vmunet Kaggle 训练包（代码从 GitHub 拉取）

本目录是 Kaggle 训练的**代码包**（约 150 KB，不包含数据集）。在 Kaggle Notebook 中会**直接从 GitHub 仓库拉取/更新代码**，因此：

- **数据集只需上传一次**（Kaggle Dataset）
- **代码以后修改只需要 `git push` 到 GitHub**，在 Kaggle 重新运行代码拉取单元格即可，不需要任何重新上传
- 训练：**Kvasir-SEG**（train 800 / val 100），验证集 loss 最低的权重用于测试
- 测试：**Kvasir-SEG test**（100，同域参考）+ **CVC-ClinicDB**（612，零样本）+ **CVC-ColonDB**（380，零样本）
- 默认超参与原论文/原仓库一致：256×256、batch 8、250 epochs、AdamW（lr=1e-3, wd=1e-2）、CosineAnnealingLR（T_max=50, eta_min=1e-5）、BCE+Dice、drop_path=0.4、seed=42

GitHub 仓库与路径：

- 仓库：<https://github.com/XiaoHG/H-vmunet.git>（public，默认分支 `main`）
- 代码目录：仓库内 `h-vmunet-kaggle-train/`（本目录）

---

## 1. 目录结构

**代码包（本目录，`h-vmunet-kaggle-train/`，推送到 GitHub）**

```text
h-vmunet-kaggle-train/
├── train_kaggle.py          # 训练 + 零样本测试主入口
├── setup_kaggle.sh          # Kaggle 依赖一键安装（先装预编译 wheel，再回退源码编译）
├── install_mamba_wheels.py  # 按当前 Python/torch/CUDA 自动匹配并安装官方预编译 wheel
├── kaggle_run.ipynb         # 可直接导入 Kaggle 的 Notebook（GitHub 拉取代码版）
├── README.md                # 本文件
└── models/
    ├── __init__.py
    ├── H_vmunet.py          # H-vmunet 模型（与原仓库一致）
    └── vmamba.py            # SS2D；新增纯 PyTorch selective_scan 回退（仅无 CUDA 时调试用）
```

**数据集目录（位于上一级 `../datasets/`，约 201 MB，上传为 Kaggle 数据 Dataset；不提交到 Git）**

```text
datasets/
├── Kvasir-SEG/{train,val,test}/{images,masks} + splits.json
├── CVC-ClinicDB/{images,masks}
└── CVC-ColonDB/{images,masks}
```

数据集说明：

- Kvasir-SEG 1000 对按 `splits.json` 固定划分（800/100/100，seed=42 打乱，**不保证与原论文划分一致**）。
- CVC-ClinicDB 612 对、CVC-ColonDB 380 对只用于零样本测试；CVC-ColonDB 来源自带 34 张重复图像，按原样保留未去重（唯一图像 346 张）。

---

## 2. 在 Kaggle 上运行（GitHub 拉取代码）

整体流程：**仓库已 push 代码 → Kaggle 上传数据 Dataset（一次）→ Notebook 每次运行时从 GitHub clone/pull 代码**。

### 第 0 步：把代码推送到 GitHub（本地一次性操作）

当前本地的 `h-vmunet-kaggle-train/` 还未纳入 Git，需要先提交并推送：

```bash
cd /Users/xiaohg/paper/polyp_seg/code/H-vmunet
git add .gitignore h-vmunet-kaggle-train
git commit -m "Add H-vmunet Kaggle training package"
git push origin main
```

推送后在 GitHub 上确认 `h-vmunet-kaggle-train/train_kaggle.py` 存在：
<https://github.com/XiaoHG/H-vmunet/tree/main/h-vmunet-kaggle-train>

> 仓库 `.gitignore` 已忽略 `datasets/`、`kaggle-*.zip`、`__pycache__/`、`.DS_Store`，不会把 201 MB 数据误提交到 Git。

### 第 1 步：上传数据 Dataset（只需一次，约 201 MB）

方式 A（推荐，先压缩再上传，Kaggle 会自动解压）：

```bash
cd /Users/xiaohg/paper/polyp_seg/code/H-vmunet/datasets
zip -r ../kaggle-polyp-datasets.zip Kvasir-SEG CVC-ClinicDB CVC-ColonDB -x "*.DS_Store"
```

1. 打开 [kaggle.com](https://www.kaggle.com) → **Datasets** → **New Dataset**。
2. 上传 `kaggle-polyp-datasets.zip`（或直接拖入 `datasets` 文件夹）。
3. 标题 / URL slug 填例如 `polyp-seg-datasets`，点击 **Create**。
4. 上传完成后挂载路径为 `/kaggle/input/polyp-seg-datasets/Kvasir-SEG/...` 等（多套一层目录也没关系，脚本会自动递归查找）。

> 方式 B：在 New Dataset 页面直接拖入 `datasets` 文件夹也可以（保留内部 `Kvasir-SEG/` 等子目录）。

### 第 2 步：创建 Notebook 并设置

1. 点击 **Create** → **New Notebook**。
2. 右侧 **Add Input**（+ Add Input）→ 只需添加**数据 Dataset**（如 `polyp-seg-datasets`）。**不需要**再添加代码 Dataset。
3. 右侧 **Settings**：
   - **Accelerator**：选择 **GPU T4 x2**
   - **Internet**：打开（**On**，拉取 GitHub 代码和安装依赖都需要）
   - ⚠️ **不要选 GPU P100**（计算能力 sm60，`mamba_ssm` 的 CUDA kernel 至少需要 sm70）；也不要选 CPU / TPU。

### 第 3 步：运行

#### 方式 A：导入现成 Notebook（推荐）

1. 在 Notebook 页面选择 **File → Import Notebook**，上传本地 `h-vmunet-kaggle-train/kaggle_run.ipynb`。
2. 导入后确认右侧已 **Add Input** 数据 Dataset，Settings 为 **GPU T4 x2 + Internet On**（导入后可能需要重新选一次）。
3. 点击 **Run All**。Notebook 会自动：
   - 从 GitHub clone（或更新）代码到 `/kaggle/working/hvmunet_code`，并打印当前 commit；
   - 检查 GPU 与三个数据目录；
   - 运行代码包中的 `setup_kaggle.sh` 安装 `mamba_ssm`（优先预编译 wheel，通常 1–2 分钟）；
   - 执行 250 epoch 训练，然后在三个测试集上评估并打印指标。

#### 方式 B：新建 Notebook 粘贴单元格

**单元格 1：从 GitHub 拉取/更新代码 + 检查环境与数据**

```python
import glob, os, shutil, subprocess, sys, time
import torch

# ===== 可按需修改 =====
REPO_URL = "https://github.com/XiaoHG/H-vmunet.git"
BRANCH = "main"
REPO_SUBDIR = "h-vmunet-kaggle-train"
CODE_DIR = "/kaggle/working/hvmunet_code"
OUTPUT_DIR = "/kaggle/working/hvmunet_output"
# =====================

print("torch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未检测到 GPU")

def clone_code():
    if os.path.isdir(CODE_DIR):
        shutil.rmtree(CODE_DIR)
    print("克隆代码仓库:", REPO_URL, "分支:", BRANCH, flush=True)
    subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH, REPO_URL, CODE_DIR], check=True)

if os.path.isdir(os.path.join(CODE_DIR, ".git")):
    print("更新已有代码仓库:", CODE_DIR, flush=True)
    try:
        subprocess.run(["git", "-C", CODE_DIR, "fetch", "origin", BRANCH], check=True)
        subprocess.run(["git", "-C", CODE_DIR, "reset", "--hard", "FETCH_HEAD"], check=True)
    except subprocess.CalledProcessError:
        clone_code()
else:
    clone_code()

commit = subprocess.run(["git", "-C", CODE_DIR, "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True, check=True).stdout.strip()
print("当前代码 commit:", commit)

SCRIPT = os.path.join(CODE_DIR, REPO_SUBDIR, "train_kaggle.py")
if not os.path.exists(SCRIPT):
    hits = glob.glob(os.path.join(CODE_DIR, "**", "train_kaggle.py"), recursive=True)
    if hits:
        SCRIPT = hits[0]
if not os.path.exists(SCRIPT):
    raise RuntimeError("未找到 train_kaggle.py：请确认已 git push 到 GitHub 的 main 分支")
SETUP = os.path.join(os.path.dirname(SCRIPT), "setup_kaggle.sh")

for name in ["Kvasir-SEG", "CVC-ClinicDB", "CVC-ColonDB"]:
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    print(f"数据 {name}:", hits[0] if hits else "未找到（请 Add Input 数据 Dataset）")

print("训练脚本:", SCRIPT)
print("输出目录:", OUTPUT_DIR)
```

**单元格 2：安装依赖（运行代码包内的 `setup_kaggle.sh`）**

```python
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    print("mamba_ssm 已可用:", selective_scan_fn)
except Exception as e:
    import os, subprocess
    print("未检测到 mamba_ssm，运行 setup_kaggle.sh ...", repr(e), flush=True)
    if not os.path.exists(SETUP):
        raise RuntimeError("未找到 setup_kaggle.sh，请先运行单元格 1 拉取 GitHub 代码")
    subprocess.run(["bash", SETUP], check=True)
```

`setup_kaggle.sh` 会根据当前 Python / PyTorch / CUDA / cxx11 ABI，先自动从 GitHub Releases 安装匹配的 `mamba_ssm` 预编译 wheel（无需编译，通常 1–2 分钟）；找不到匹配 wheel 时才回退到源码编译（限制为当前 GPU 架构、显示编译进度）。

**单元格 3：开始训练**

```python
cmd = [sys.executable, "-u", SCRIPT,
       "--epochs", "250", "--batch_size", "8",
       "--output_dir", OUTPUT_DIR]
print("运行:", " ".join(cmd))
subprocess.run(cmd, check=True)
```

**单元格 4：查看结果**

```python
import json, os
res = json.load(open(os.path.join(OUTPUT_DIR, "results.json")))
for name, m in res["test"].items():
    print(f"{name:16s} | n={m['n']:4d} | Dice={m['dice']:.4f} | IoU={m['iou']:.4f} | "
          f"HD95={m['hd95']:.2f} | Acc={m['accuracy']:.4f} | Sen={m['sensitivity']:.4f} | Spe={m['specificity']:.4f}")
```

### 第 4 步：以后如何更新代码

1. 在本地修改 `h-vmunet-kaggle-train/` 下的代码，提交并推送到 GitHub：
   ```bash
   cd /Users/xiaohg/paper/polyp_seg/code/H-vmunet
   git add h-vmunet-kaggle-train
   git commit -m "Update Kaggle training code"
   git push origin main
   ```
2. 在 Kaggle Notebook 中重新运行**单元格 1**：已有的 `/kaggle/working/hvmunet_code` 会 `git fetch + reset --hard FETCH_HEAD` 更新到最新 commit（并打印新的 commit 号）。
3. 重新运行后续训练单元格即可。

**不需要重新上传任何 Kaggle Dataset，也不需要重新导入 Notebook。**（注意：`/kaggle/working/hvmunet_code` 每次会被重置为 GitHub 上的版本，请把改动做在本地并 push，不要只在 Kaggle 里改代码。）

---

## 3. 命令行参数说明

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--data_root` | `None` | 数据根目录；留空时自动查找 `--data_root` → 脚本同目录/上级目录的 `datasets/` → `/kaggle/input/` 下的 `Kvasir-SEG` 等目录 |
| `--output_dir` | `/kaggle/working/hvmunet_output` | 输出目录（本地运行时默认 `./hvmunet_output`） |
| `--epochs` | `250` | 训练轮数 |
| `--batch_size` | `8` | 训练 batch size |
| `--lr` | `0.001` | AdamW 学习率 |
| `--weight_decay` | `0.01` | AdamW weight decay |
| `--seed` | `42` | 随机种子 |
| `--num_workers` | `2` | DataLoader 工作进程数 |
| `--img_size` | `256` | 输入尺寸（需为 32 的倍数，原论文为 256） |
| `--val_batch_size` / `--test_batch_size` | `1` | 验证/测试 batch size |
| `--eval_interval` | `1` | 每多少 epoch 计算一次验证指标（val loss 每 epoch 都算） |
| `--device` | `auto` | `auto/cuda/mps/cpu`，auto 依次选 CUDA、MPS、CPU |
| `--amp` | 关闭 | 仅 CUDA 生效，开启 fp16 混合精度，可加速 T4 训练 |
| `--resume` | `None` | 从 `latest.pth` 断点续训 |
| `--weights` | `None` | 加载模型权重（可配合 `--skip_train` 只测试，也可作为训练初始化） |
| `--skip_train` | 关闭 | 跳过训练只做测试（需 `--weights` 或已有 `checkpoints/best.pth`） |
| `--allow_fallback_scan` | 关闭 | CUDA 上未安装 mamba_ssm 时强制用纯 PyTorch 回退（极慢，仅调试） |
| `--max_train_samples` / `--max_val_samples` / `--max_test_samples` | `0` | 调试用：只取前 N 个样本，0 表示全部 |

如果自动查找数据失败（例如同时挂了多份数据），可显式指定数据 Dataset 的挂载目录：

```python
cmd = [sys.executable, "-u", SCRIPT,
       "--data_root", "/kaggle/input/polyp-seg-datasets",
       "--epochs", "250", "--batch_size", "8", "--output_dir", OUTPUT_DIR]
```

---

## 4. 常用操作示例

在 Kaggle Notebook 中 `SCRIPT` 是单元格 1 定位到的训练脚本路径（`/kaggle/working/hvmunet_code/h-vmunet-kaggle-train/train_kaggle.py`），`OUTPUT_DIR` 为 `/kaggle/working/hvmunet_output`。

**快速验证流程（依赖装好后约 1 分钟）**

```python
cmd = [sys.executable, "-u", SCRIPT, "--epochs", "1",
       "--max_train_samples", "8", "--max_val_samples", "4", "--max_test_samples", "4",
       "--output_dir", "/kaggle/working/hvmunet_smoke"]
subprocess.run(cmd, check=True)
```

**正式训练（默认 250 epochs）**

```python
cmd = [sys.executable, "-u", SCRIPT, "--epochs", "250", "--batch_size", "8",
       "--output_dir", OUTPUT_DIR]
subprocess.run(cmd, check=True)
```

**开启 AMP 加速（T4 GPU 推荐尝试）**

```python
cmd = [sys.executable, "-u", SCRIPT, "--epochs", "250", "--batch_size", "8", "--amp",
       "--output_dir", OUTPUT_DIR]
subprocess.run(cmd, check=True)
```

> 若发现训练不稳定可去掉 `--amp`。

**仅测试已有权重（例如官方预训练权重或自己保存的 `best.pth`）**

```python
cmd = [sys.executable, "-u", SCRIPT, "--skip_train",
       "--weights", "/kaggle/input/<权重 dataset>/best.pth",
       "--output_dir", "/kaggle/working/hvmunet_test"]
subprocess.run(cmd, check=True)
```

支持本脚本保存的 `best.pth`/`latest.pth`（含 `model_state_dict`），也支持官方 README 中下载的纯 `state_dict` 权重。

**断点续训（同一次 Kaggle 会话内）**

```python
cmd = [sys.executable, "-u", SCRIPT,
       "--resume", "/kaggle/working/hvmunet_output/checkpoints/latest.pth",
       "--epochs", "250", "--output_dir", OUTPUT_DIR]
subprocess.run(cmd, check=True)
```

**断点续训（新会话：先把上次的 `latest.pth` 上传为新 Dataset）**

```python
cmd = [sys.executable, "-u", SCRIPT,
       "--resume", "/kaggle/input/<ckpt-dataset>/latest.pth",
       "--epochs", "250", "--output_dir", OUTPUT_DIR]
subprocess.run(cmd, check=True)
```

`latest.pth` 中包含模型、优化器、调度器状态以及**最佳模型权重**；续训时会自动重建 `best.pth` 并从上次 epoch+1 继续。

**多随机种子实验**

```python
cmd = [sys.executable, "-u", SCRIPT, "--seed", "123",
       "--output_dir", "/kaggle/working/hvmunet_seed123"]
subprocess.run(cmd, check=True)
```

本地命令行（在本地 `h-vmunet-kaggle-train/` 目录下运行）用法相同，例如：

```bash
python train_kaggle.py --epochs 250 --batch_size 8 --output_dir ./hvmunet_output
```

---

## 5. 输出文件

默认输出在 `/kaggle/working/hvmunet_output/`：

| 文件 | 说明 |
|---|---|
| `checkpoints/best.pth` | 验证集 loss 最低的权重（训练结束后自动加载并测试） |
| `checkpoints/latest.pth` | 最新 epoch 的完整检查点（含最佳权重，用于 `--resume`） |
| `history.csv` | 每个 epoch 的 lr、train/val loss 及验证指标 |
| `results.json` | 三个测试集的最终指标与配置 |
| `train.log` | 完整训练日志 |

测试集指标（`results.json`）：

- `Kvasir-SEG-test`：同域测试集（100 张）
- `CVC-ClinicDB`：零样本（612 张）
- `CVC-ColonDB`：零样本（380 张）

每张图单独计算后取平均：`dice`、`iou`、`accuracy`、`sensitivity`、`specificity`、`hd95`，同时记录 `loss`。

---

## 6. Kaggle 使用注意事项

- **代码来源**：Kaggle 上运行的是 GitHub `main` 分支的最新 commit（克隆在 `/kaggle/working/hvmunet_code`）。本地改代码后一定要 `git push`；未 push 的改动 Kaggle 看不到。单元格 1 会打印当前 commit 号，可用于确认是否已更新。
- **运行时长**：Kaggle 单次 Notebook 会话 GPU 上限 12 小时，每周约 30 GPU 小时配额。250 epochs 在 T4 上通常可以跑完；若担心超时，可开 `--amp`、减少 epochs，或中断后用 `--resume` 续训。
- **保存结果**：训练完成后执行 **Save Version → Save & Run All (Commit)**，或等待会话结束后在 Notebook 的 **Output** 区域下载 `/kaggle/working/` 下的输出文件（输出上限 20 GB，本脚本输出 < 1 GB）。
  - 直接关闭浏览器页面不会立刻停止运行，但为了稳定建议用 Save & Run All 后台运行。
- **只使用第一块 GPU**：`GPU T4 x2` 提供两块卡，脚本只用 `cuda:0`（模型仅 8.97M 参数，单卡足够）。
- `/kaggle/input` 是只读目录，不要把它设为 `--output_dir`；脚本默认写 `/kaggle/working`。
- **指标口径**：本脚本按息肉分割论文常用口径计算**每张图的平均指标**并额外计算 HD95；原仓库 `engine.py` 是整集像素级 micro 聚合且没有 HD95，因此与直接跑原仓库得到的数值会有差异，属正常现象。
- Kvasir 划分使用数据 Dataset 中 `Kvasir-SEG/splits.json`（固定名单），多次训练共用同一划分，仅训练种子变化（通过 `--seed`）。

---

## 7. 常见问题（FAQ）

1. **报错 "CUDA 不可用" 或找不到 GPU？**
   在 Notebook 右侧 Settings 里把 Accelerator 设为 **GPU T4 x2**，并确认 Internet 为 **On**。Notebook 运行中修改 Settings 后需要重新运行。

2. **报错 "当前 GPU 计算能力过低" / 选了 P100？**
   `mamba_ssm` 的 CUDA kernel 要求计算能力 ≥ sm70。Kaggle 的 **P100 是 sm60**，不支持；请改用 **GPU T4 x2**（sm75）。

3. **`mamba_ssm` 安装很久没有输出 / 卡住？（PyPI 上只有源码包）**
   - 原因：`mamba-ssm`、`causal-conv1d` 在 PyPI 上只有源码包，`pip install` 会用 nvcc 现场编译 CUDA 扩展，Kaggle 4 核 CPU 上可能耗时很久；如果加了 `-q` 则完全看不到进度。
   - 处理：先在菜单选择 **Kernel → Interrupt** 中断，确认 Settings 为 **GPU T4 x2**、**Internet On**，运行单元格 1 拉取最新代码，再运行单元格 2（或下面命令）运行 `setup_kaggle.sh`；它会优先安装官方预编译 wheel（通常 1–2 分钟）：
     ```python
     import subprocess
     subprocess.run(["bash", SETUP], check=True)
     ```
     环境查看：
     ```python
     import torch, sys
     print(sys.version.split()[0], torch.__version__, torch.version.cuda,
           torch.cuda.get_device_capability(0), torch._C._GLIBCXX_USE_CXX11_ABI)
     ```
   - 若脚本提示没有匹配的 wheel 并回退源码编译，会显示 nvcc 编译进度并限制只编译 T4 架构（`TORCH_CUDA_ARCH_LIST=7.5`、`MAX_JOBS=2`），请耐心等待并观察输出。也可手动指定版本源码编译：
     ```bash
     !TORCH_CUDA_ARCH_LIST=7.5 MAX_JOBS=2 python -m pip install -v --no-build-isolation --no-deps causal-conv1d==1.4.0 mamba-ssm==2.2.2
     ```
   - 若 GitHub API 被限流或网络失败，脚本会回退源码编译；稍后重试 `install_mamba_wheels.py` 即可用 wheel。
   - **不要**在 CUDA 上用 `--allow_fallback_scan` 代替安装：纯 PyTorch 回退非常慢，不适合真实训练（脚本默认会拒绝并给出提示）。

4. **提示找不到数据集（未找到 Kvasir-SEG 等）？**
   确认 Notebook 右侧 **Add Input** 中已添加数据 Dataset（含 `Kvasir-SEG/`、`CVC-ClinicDB/`、`CVC-ColonDB/`）。可以查看单元格 1 打印的检查结果，或用显式路径：
   ```python
   cmd = [sys.executable, "-u", SCRIPT, "--data_root", "/kaggle/input/<数据Dataset的slug>",
          "--epochs", "250", "--batch_size", "8", "--output_dir", OUTPUT_DIR]
   ```
   或检查数据 Dataset 的文件结构：`!ls /kaggle/input/<数据Dataset的slug>`。

5. **找不到 `train_kaggle.py` / GitHub 拉取代码失败？**
   - 确认 Notebook Settings 中 **Internet = On**（Kaggle 访问 GitHub 需要联网）。
   - 确认本地已 `git add/commit/push` 到 GitHub，并在 GitHub 网页确认分支 `main` 下存在 `h-vmunet-kaggle-train/train_kaggle.py`。
   - 若使用 Fork 或不同分支，修改单元格 1 顶部的 `REPO_URL` / `BRANCH`。
   - 若仓库改为私有：在 Kaggle Notebook 的 **Add-ons → Secrets** 中添加 `GITHUB_TOKEN`，在单元格 1 克隆前设置（不要把 token 打印出来）：
     ```python
     from kaggle_secrets import UserSecretsClient
     token = UserSecretsClient().get_secret("GITHUB_TOKEN")
     REPO_URL = f"https://x-access-token:{token}@github.com/XiaoHG/H-vmunet.git"
     ```

6. **显存不足（OOM）？**
   减小 batch size：`--batch_size 4`（或 `2`），或者开启 `--amp`。

7. **12 小时不够跑完 250 epochs？**
   优先加 `--amp`（T4 上通常更快）；或把 `--epochs` 设为 150/200；或让会话中断后用 `--resume` 续训（见第 4 节）。

8. **结果和原论文 / 原仓库对不上？**
   检查：① 指标体系不同（本脚本 per-image mean + HD95，原仓库是整集像素级 micro 聚合）；② Kvasir 划分来自 `splits.json`，不一定与原论文相同；③ 随机种子与是否开启 AMP；④ 原论文是 250 epochs、batch 8、未开 AMP。

9. **能否在本机 Mac 上调试？**
   可以，但仅限流程验证。在 `polyp_seg` 环境中没有 CUDA / `mamba_ssm`，`models/vmamba.py` 会自动回退到纯 PyTorch 的 selective_scan 实现（CPU/MPS 可用，但很慢；M4 上 256×256 单张前向约 16 秒，无法完整训练）。本地运行会自动使用上一级的 `../datasets/`（无需重复拷贝数据集）：
   ```bash
   conda activate polyp_seg
   cd /Users/xiaohg/paper/polyp_seg/code/H-vmunet/h-vmunet-kaggle-train
   python train_kaggle.py --epochs 1 --batch_size 2 --img_size 64 \
       --max_train_samples 2 --max_val_samples 2 --max_test_samples 2 \
       --num_workers 0 --device cpu --output_dir /tmp/hvmunet_smoke
   ```

10. **可以使用官方预训练权重吗？**
    可以。下载原仓库 README 中的权重后上传为 Kaggle Dataset，用 `--skip_train --weights /kaggle/input/<slug>/xxx.pth` 直接测试 CVC-ClinicDB / CVC-ColonDB / Kvasir test。

---

## 8. 与原始 H-vmunet 代码的差异

- **代码/数据解耦**：代码托管在 GitHub，Notebook 每次从 GitHub clone/pull 最新 commit；数据集单独作为 Kaggle Dataset 上传一次。训练脚本直接读取数据集中的原始图片与掩码，在内存中 resize 到 256×256 并二值化掩码（Kvasir 官方 JPEG 掩码为 RGB，已转灰度），无需预先转换 `.npy`。
- **归一化等价**：原 `dataset_normalized` 先做全局 z-score 再逐图 min-max 到 `[0,255]`，数学上等价于逐图 min-max 到 `[0,255]`，已按等价方式实现；训练增强（rot90+翻转、20°~80° 随机旋转）与原 `loader.py` 一致。
- **修复丢样本问题**：原仓库验证/测试 DataLoader 使用 `drop_last=True` 且 `batch_size=1`，会丢掉最后一张图；本脚本改为 `drop_last=False`。
- **多测试集零样本评估**：训练结束后自动在 Kvasir-SEG test、CVC-ClinicDB、CVC-ColonDB 上评估，并保存 `results.json`（原仓库只有单一测试集）。
- **完整指标**：按单张图计算 Dice、IoU、Accuracy、Sensitivity、Specificity、HD95（HD95 使用 scipy 实现，无需 medpy 额外依赖）。
- **设备支持**：不硬编码 `.cuda()` 和 `DataParallel`，自动选择 CUDA / MPS / CPU。
- **Mamba 算子**：CUDA 环境优先安装 `mamba_ssm` 官方预编译 wheel 并使用其 `selective_scan_fn`；无 CUDA 扩展时回退到纯 PyTorch 实现并给出警告（仅用于本地调试）。
- **断点续训**：每个 epoch 保存 `latest.pth`（含最佳模型状态），支持 Kaggle 时间/会话中断后继续训练。
- 训练超参（模型结构、优化器、学习率调度、损失函数、epoch、batch、seed、drop_path）与原仓库 `configs/config_setting.py` 保持一致。

---

## 9. 引用

```bibtex
@article{wu2025h,
  title={H-vmunet: High-order vision mamba unet for medical image segmentation},
  author={Wu, Renkai and Liu, Yinghao and Liang, Pengchen and Chang, Qing},
  journal={Neurocomputing},
  pages={129447},
  year={2025},
  publisher={Elsevier}
}
```
