#!/usr/bin/env python3
"""H-vmunet Kaggle 训练与评测脚本 (自包含版本)。

- 训练数据: Kvasir-SEG train (800) / val (100)
- 测试数据: Kvasir-SEG test (100, 同域) + CVC-ClinicDB (612) + CVC-ColonDB (380, 零样本)
- 数据自动查找: 依次查找 --data_root、脚本同目录/上级目录的 datasets/、/kaggle/input/ 下的对应目录
  支持把数据集作为单独的 Kaggle Dataset 上传（Notebook 中 Add Input 后自动识别）
- 输出默认写到 /kaggle/working/hvmunet_output (本地运行时写到 ./hvmunet_output)

用法示例:
    python train_kaggle.py --epochs 250 --batch_size 8
    python train_kaggle.py --skip_train --weights ./checkpoints/best.pth
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from models.H_vmunet import H_vmunet  # noqa: E402
import models.vmamba as vmamba  # noqa: E402

DATASET_NAMES = ["Kvasir-SEG", "CVC-ClinicDB", "CVC-ColonDB"]
IMG_EXTS = (".png", ".jpg", ".jpeg")
MODEL_CONFIG = {
    "num_classes": 1,
    "input_channels": 3,
    "c_list": [8, 16, 32, 64, 128, 256],
    "split_att": "fc",
    "bridge": True,
    "drop_path_rate": 0.4,
}


# ----------------------------------------------------------------------------
# Logger / random seed
# ----------------------------------------------------------------------------
class Logger:
    def __init__(self, log_file=None):
        self.file = open(log_file, "a", encoding="utf-8") if log_file else None

    def __call__(self, msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.file is not None:
            self.file.write(line + "\n")
            self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def resolve_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # 旧版本 PyTorch 没有 weights_only 参数
        return torch.load(path, map_location=map_location)


# ----------------------------------------------------------------------------
# Dataset discovery / loading
# ----------------------------------------------------------------------------
def scan_for_datasets(root: Path, max_depth=5):
    found = {}
    root = Path(root)
    if not root.exists():
        return found
    base_parts = len(root.parts)
    for cur, dirs, _ in os.walk(root):
        depth = len(Path(cur).parts) - base_parts
        if depth >= max_depth:
            dirs[:] = []
        for d in list(dirs):
            if d in DATASET_NAMES and d not in found:
                found[d] = Path(cur) / d
                dirs.remove(d)
        if len(found) == len(DATASET_NAMES):
            break
    return found


def resolve_datasets(data_root=None):
    candidates = []
    if data_root:
        candidates.append(Path(data_root))
    candidates += [HERE / "datasets", HERE.parent / "datasets", Path.cwd() / "datasets"]
    if Path("/kaggle/input").exists():
        candidates.append(Path("/kaggle/input"))

    found = {}
    for c in candidates:
        res = scan_for_datasets(c)
        for k, v in res.items():
            found.setdefault(k, v)
        if all(k in found for k in DATASET_NAMES):
            break
    return found


def validate_dataset(name, path):
    if name == "Kvasir-SEG":
        for split in ["train", "val", "test"]:
            assert (path / split / "images").is_dir(), f"缺少目录: {path / split / 'images'}"
            assert (path / split / "masks").is_dir(), f"缺少目录: {path / split / 'masks'}"
    else:
        assert (path / "images").is_dir(), f"缺少目录: {path / 'images'}"
        assert (path / "masks").is_dir(), f"缺少目录: {path / 'masks'}"


def list_pairs(img_dir, mask_dir):
    mask_index = {}
    for f in sorted(os.listdir(mask_dir)):
        if f.lower().endswith(IMG_EXTS):
            mask_index[Path(f).stem] = Path(mask_dir) / f
    pairs = []
    for f in sorted(os.listdir(img_dir)):
        if not f.lower().endswith(IMG_EXTS):
            continue
        stem = Path(f).stem
        if stem in mask_index:
            pairs.append((Path(img_dir) / f, mask_index[stem]))
    if not pairs:
        raise RuntimeError(f"未在 {img_dir} / {mask_dir} 找到配对的图片和掩码")
    return pairs


def load_split(img_dir, mask_dir, img_size, max_samples=0):
    pairs = list_pairs(img_dir, mask_dir)
    if max_samples and max_samples > 0:
        pairs = pairs[:max_samples]
    imgs = np.zeros((len(pairs), img_size, img_size, 3), dtype=np.uint8)
    masks = np.zeros((len(pairs), img_size, img_size), dtype=np.uint8)
    for i, (ip, mp) in enumerate(pairs):
        im = Image.open(ip).convert("RGB").resize((img_size, img_size), Image.BILINEAR)
        imgs[i] = np.asarray(im, dtype=np.uint8)
        mk = Image.open(mp).convert("L").resize((img_size, img_size), Image.NEAREST)
        masks[i] = (np.asarray(mk) > 127).astype(np.uint8) * 255
    return imgs, masks


class PolypDataset(Dataset):
    """与原始 isic_loader 保持一致: 每张图像归一化到 [0,255] + 原训练增强。"""

    def __init__(self, images, masks, train=False):
        self.images = images
        self.masks = masks
        self.train = train

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx].astype(np.float32).copy()  # HWC, 0..255
        mask = (self.masks[idx].astype(np.float32) / 255.0).copy()  # HW, 0/1

        if self.train:
            if np.random.random() > 0.5:
                k = np.random.randint(0, 4)
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)
                axis = np.random.randint(0, 2)
                img = np.flip(img, axis=axis).copy()
                mask = np.flip(mask, axis=axis).copy()
            if np.random.random() > 0.5:
                angle = np.random.randint(20, 80)
                img = ndimage.rotate(img, angle, order=0, reshape=False)
                mask = ndimage.rotate(mask, angle, order=0, reshape=False)

        # 原始 dataset_normalized 的全局 z-score 在逐图 min-max 后会完全抵消，
        # 因此等价于逐图 min-max 缩放到 [0, 255]。
        mn, mx = float(img.min()), float(img.max())
        if mx > mn:
            img = (img - mn) / (mx - mn) * 255.0
        else:
            img = np.zeros_like(img)

        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask[None])).float()
        return img, mask


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


# ----------------------------------------------------------------------------
# Loss / metrics
# ----------------------------------------------------------------------------
class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bceloss = nn.BCELoss()

    def forward(self, pred, target):
        return self.bceloss(pred.view(pred.size(0), -1), target.view(target.size(0), -1))


class DiceLoss(nn.Module):
    def forward(self, pred, target):
        smooth = 1
        size = pred.size(0)
        pred_ = pred.view(size, -1)
        target_ = target.view(size, -1)
        intersection = pred_ * target_
        dice_score = (2 * intersection.sum(1) + smooth) / (pred_.sum(1) + target_.sum(1) + smooth)
        return 1 - dice_score.sum() / size


class BceDiceLoss(nn.Module):
    def __init__(self, wb=1, wd=1):
        super().__init__()
        self.bce = BCELoss()
        self.dice = DiceLoss()
        self.wb = wb
        self.wd = wd

    def forward(self, pred, target):
        return self.wd * self.dice(pred, target) + self.wb * self.bce(pred, target)


def hd95(pred_bin, gt_bin):
    """95% Hausdorff Distance (与 medpy 口径一致, 仅依赖 scipy)。"""
    if not pred_bin.any() and not gt_bin.any():
        return 0.0
    if not pred_bin.any() or not gt_bin.any():
        return float(np.hypot(*pred_bin.shape))
    struct = generate_binary_structure(2, 1)
    pred_surf = pred_bin ^ binary_erosion(pred_bin, structure=struct, border_value=0)
    gt_surf = gt_bin ^ binary_erosion(gt_bin, structure=struct, border_value=0)
    if not pred_surf.any() or not gt_surf.any():
        return float(np.hypot(*pred_bin.shape))
    dt_gt = distance_transform_edt(~gt_surf)
    dt_pred = distance_transform_edt(~pred_surf)
    distances = np.concatenate([dt_gt[pred_surf], dt_pred[gt_surf]])
    return float(np.percentile(distances, 95))


def compute_batch_records(prob, gt):
    """按单张图计算 Dice/IoU/Acc/Sensitivity/Specificity/HD95。"""
    records = []
    for p, g in zip(prob, gt):
        pred = p >= 0.5
        tp = np.logical_and(pred, g).sum(dtype=np.float64)
        fp = np.logical_and(pred, ~g).sum(dtype=np.float64)
        fn = np.logical_and(~pred, g).sum(dtype=np.float64)
        tn = np.logical_and(~pred, ~g).sum(dtype=np.float64)
        records.append({
            "dice": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 1.0,
            "iou": float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 1.0,
            "accuracy": float((tp + tn) / (tp + fp + fn + tn + 1e-7)),
            "sensitivity": float(tp / (tp + fn + 1e-7)),
            "specificity": float(tn / (tn + fp + 1e-7)),
            "hd95": hd95(pred, g),
        })
    return records


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, compute_hd=True):
    model.eval()
    losses, records = [], []
    for img, msk in loader:
        img = img.to(device, non_blocking=True).float()
        msk_dev = msk.to(device, non_blocking=True).float()
        out = model(img)
        if criterion is not None:
            losses.append(criterion(out, msk_dev).item())
        prob = out[:, 0].detach().cpu().numpy()
        gt = msk[:, 0].numpy() >= 0.5
        recs = compute_batch_records(prob, gt)
        if not compute_hd:
            for r in recs:
                r.pop("hd95", None)
        records.extend(recs)

    keys = ["dice", "iou", "accuracy", "sensitivity", "specificity"] + (["hd95"] if compute_hd else [])
    summary = {k: float(np.mean([r[k] for r in records])) for k in keys} if records else {}
    summary["loss"] = float(np.mean(losses)) if losses else float("nan")
    summary["n"] = len(records)
    return summary, records


# ----------------------------------------------------------------------------
# Train / test
# ----------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, amp=False, log=print):
    model.train()
    total_loss, n = 0.0, 0
    for img, msk in loader:
        img = img.to(device, non_blocking=True).float()
        msk = msk.to(device, non_blocking=True).float()
        optimizer.zero_grad(set_to_none=True)
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(img)
                loss = criterion(out, msk)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(img)
            loss = criterion(out, msk)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * img.size(0)
        n += img.size(0)
    return total_loss / max(n, 1)


def load_model_weights(model, path):
    obj = torch_load(path, map_location="cpu")
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)


def parse_args():
    p = argparse.ArgumentParser(description="H-vmunet Kaggle training/testing")
    p.add_argument("--data_root", type=str, default=None, help="datasets 目录（留空自动查找）")
    p.add_argument("--output_dir", type=str, default=None, help="输出目录（留空自动选择）")
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--img_size", type=int, default=256, help="需为 32 的倍数；默认 256 与原论文一致")
    p.add_argument("--val_batch_size", type=int, default=1)
    p.add_argument("--test_batch_size", type=int, default=1)
    p.add_argument("--eval_interval", type=int, default=1, help="每多少个 epoch 计算一次验证集指标（loss 每 epoch 都算）")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--amp", action="store_true", help="仅在 CUDA 上启用混合精度，可加速 T4 训练")
    p.add_argument("--resume", type=str, default=None, help="从 latest.pth 断点续训")
    p.add_argument("--weights", type=str, default=None, help="加载模型权重（配合 --skip_train 仅测试，或用于初始化）")
    p.add_argument("--skip_train", action="store_true", help="跳过训练，只做测试（需要 --weights 或 --resume）")
    p.add_argument("--allow_fallback_scan", action="store_true",
                   help="CUDA 上未安装 mamba_ssm 时仍强制使用纯 PyTorch 回退（极慢，仅调试）")
    p.add_argument("--max_train_samples", type=int, default=0, help="调试用：只取前 N 个训练样本，0=全部")
    p.add_argument("--max_val_samples", type=int, default=0, help="调试用：只取前 N 个验证样本，0=全部")
    p.add_argument("--max_test_samples", type=int, default=0, help="调试用：每个测试集只取前 N 张，0=全部")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.output_dir is None:
        if Path("/kaggle/working").is_dir() and os.access("/kaggle/working", os.W_OK):
            args.output_dir = "/kaggle/working/hvmunet_output"
        else:
            args.output_dir = str(Path.cwd() / "hvmunet_output")
    output_dir = Path(args.output_dir)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(output_dir / "train.log")

    # ---- device & scan kernel ----
    device = resolve_device(args.device)
    log(f"device: {device} | torch: {torch.__version__} | cuda available: {torch.cuda.is_available()}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)} | capability: {torch.cuda.get_device_capability(0)}")
    if not vmamba.HAS_MAMBA_KERNEL:
        msg = f"未检测到 mamba_ssm 的 CUDA selective_scan 算子 (原因: {vmamba.MAMBA_IMPORT_ERROR})"
        if device.type == "cuda" and not args.allow_fallback_scan:
            log(msg)
            raise SystemExit(
                "CUDA 设备上必须使用 mamba_ssm 的 selective_scan_fn。请先运行 setup_kaggle.sh "
                "（或 pip install --no-build-isolation causal-conv1d mamba-ssm），"
                "确实要用纯 PyTorch 回退调试请加 --allow_fallback_scan。"
            )
        log(f"[警告] {msg}，将使用纯 PyTorch 选择性扫描回退实现（仅适合调试，速度很慢）。")
    else:
        log("mamba_ssm selective_scan_fn 已可用 (CUDA kernel)。")

    # ---- datasets ----
    found = resolve_datasets(args.data_root)
    missing = [n for n in DATASET_NAMES if n not in found]
    if missing:
        raise SystemExit(
            f"未找到数据集: {missing}。已查找: --data_root / {HERE / 'datasets'} / "
            f"{HERE.parent / 'datasets'} / /kaggle/input。"
            "请确认已在 Notebook 中通过 Add Input 添加【数据集 Dataset】和【代码 Dataset】，"
            "或用 --data_root /kaggle/input/<data-slug> 显式指定数据目录。"
        )
    for name in DATASET_NAMES:
        validate_dataset(name, found[name])
    log("数据集路径: " + " | ".join(f"{n}={found[n]}" for n in DATASET_NAMES))

    # ---- model ----
    model = H_vmunet(**MODEL_CONFIG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model: H_vmunet | params: {n_params / 1e6:.2f}M | img_size: {args.img_size}")
    if args.weights:
        load_model_weights(model, args.weights)
        log(f"已加载权重: {args.weights}")

    criterion = BceDiceLoss()
    test_specs = [
        ("Kvasir-SEG-test", found["Kvasir-SEG"] / "test" / "images", found["Kvasir-SEG"] / "test" / "masks"),
        ("CVC-ClinicDB", found["CVC-ClinicDB"] / "images", found["CVC-ClinicDB"] / "masks"),
        ("CVC-ColonDB", found["CVC-ColonDB"] / "images", found["CVC-ColonDB"] / "masks"),
    ]

    # ---- evaluate-only mode ----
    if args.skip_train:
        weight_path = args.weights
        if weight_path is None:
            for cand in [ckpt_dir / "best.pth", output_dir / "best.pth"]:
                if cand.exists():
                    weight_path = str(cand)
                    break
        if weight_path is None:
            raise SystemExit("--skip_train 需要提供 --weights 或已存在的 checkpoints/best.pth")
        load_model_weights(model, weight_path)
        log(f"跳过训练，加载权重: {weight_path}")
    else:
        # ---- data ----
        kvasir = found["Kvasir-SEG"]
        t0 = time.time()
        train_imgs, train_masks = load_split(
            kvasir / "train" / "images", kvasir / "train" / "masks", args.img_size, args.max_train_samples)
        val_imgs, val_masks = load_split(
            kvasir / "val" / "images", kvasir / "val" / "masks", args.img_size, args.max_val_samples)
        log(f"数据加载完成: train={len(train_imgs)} val={len(val_imgs)} ({time.time() - t0:.1f}s)")

        train_dataset = PolypDataset(train_imgs, train_masks, train=True)
        val_dataset = PolypDataset(val_imgs, val_masks, train=False)
        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=pin,
            num_workers=args.num_workers, drop_last=False, worker_init_fn=worker_init_fn)
        val_loader = DataLoader(
            val_dataset, batch_size=args.val_batch_size, shuffle=False, pin_memory=pin,
            num_workers=0, drop_last=False)

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
        amp = bool(args.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None

        start_epoch = 1
        best_val_loss, best_epoch = float("inf"), 0
        best_model_state = None
        if args.resume:
            ckpt = torch_load(args.resume, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            best_epoch = int(ckpt.get("best_epoch", 0))
            best_model_state = ckpt.get("best_model_state_dict")
            if best_model_state is not None and not (ckpt_dir / "best.pth").exists():
                torch.save({
                    "epoch": best_epoch,
                    "model_state_dict": best_model_state,
                    "best_val_loss": best_val_loss,
                    "args": vars(args),
                }, ckpt_dir / "best.pth")
            log(f"断点续训: {args.resume} | 从 epoch {start_epoch} 开始 | best_val_loss={best_val_loss:.4f}")

        history_path = output_dir / "history.csv"
        new_history = not history_path.exists()
        history_f = open(history_path, "a", newline="", encoding="utf-8")
        writer = csv.writer(history_f)
        if new_history:
            writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_dice", "val_iou",
                             "val_accuracy", "val_sensitivity", "val_specificity", "val_hd95", "time_s"])

        log(f"开始训练: epochs={args.epochs} batch_size={args.batch_size} lr={args.lr} "
            f"weight_decay={args.weight_decay} amp={amp}")
        for epoch in range(start_epoch, args.epochs + 1):
            t0 = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                         scaler=scaler, amp=amp, log=log)
            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            compute_metrics = (epoch % max(args.eval_interval, 1) == 0) or (epoch == args.epochs)
            val_summary, _ = evaluate(model, val_loader, device, criterion=criterion,
                                      compute_hd=compute_metrics)
            dt = time.time() - t0

            val_dice = val_summary.get("dice", float("nan")) if compute_metrics else float("nan")
            val_iou = val_summary.get("iou", float("nan")) if compute_metrics else float("nan")
            msg = (f"epoch {epoch:03d}/{args.epochs} | lr {lr:.2e} | train_loss {train_loss:.4f} | "
                   f"val_loss {val_summary['loss']:.4f}")
            if compute_metrics:
                msg += (f" | val_dice {val_dice:.4f} | val_iou {val_iou:.4f} | "
                        f"val_hd95 {val_summary['hd95']:.2f}")
            msg += f" | {dt:.1f}s"
            log(msg)
            writer.writerow([
                epoch, f"{lr:.6e}", f"{train_loss:.6f}", f"{val_summary['loss']:.6f}",
                f"{val_dice:.6f}" if compute_metrics else "",
                f"{val_iou:.6f}" if compute_metrics else "",
                f"{val_summary.get('accuracy', float('nan')):.6f}" if compute_metrics else "",
                f"{val_summary.get('sensitivity', float('nan')):.6f}" if compute_metrics else "",
                f"{val_summary.get('specificity', float('nan')):.6f}" if compute_metrics else "",
                f"{val_summary.get('hd95', float('nan')):.4f}" if compute_metrics else "",
                f"{dt:.1f}",
            ])
            history_f.flush()

            is_best = val_summary["loss"] < best_val_loss
            if is_best:
                best_val_loss = val_summary["loss"]
                best_epoch = epoch
                best_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": best_model_state,
                    "val_summary": val_summary,
                    "best_val_loss": best_val_loss,
                    "args": vars(args),
                }, ckpt_dir / "best.pth")
            latest_obj = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
            }
            if best_model_state is not None:
                latest_obj["best_model_state_dict"] = best_model_state
            torch.save(latest_obj, ckpt_dir / "latest.pth")

        history_f.close()
        best_path = ckpt_dir / "best.pth"
        if best_path.exists():
            load_model_weights(model, str(best_path))
            log(f"训练完成，加载最佳模型 (epoch {best_epoch}, val_loss {best_val_loss:.4f}) 进行测试。")
        elif best_model_state is not None:
            model.load_state_dict(best_model_state)
            log(f"训练完成，加载最佳模型 (epoch {best_epoch}, val_loss {best_val_loss:.4f}) 进行测试。")
        else:
            log("训练完成，未找到 best.pth，使用当前模型测试。")

    # ---- final zero-shot / in-domain tests ----
    log("开始测试...")
    results = {"config": vars(args), "device": str(device), "test": {}}
    if not args.skip_train:
        results["best_epoch"] = best_epoch
        results["best_val_loss"] = best_val_loss

    for name, img_dir, mask_dir in test_specs:
        t0 = time.time()
        imgs, masks = load_split(img_dir, mask_dir, args.img_size, args.max_test_samples)
        ds = PolypDataset(imgs, masks, train=False)
        loader = DataLoader(ds, batch_size=args.test_batch_size, shuffle=False,
                            pin_memory=(device.type == "cuda"), num_workers=0, drop_last=False)
        summary, _ = evaluate(model, loader, device, criterion=criterion, compute_hd=True)
        results["test"][name] = summary
        log(f"[TEST] {name}: n={summary['n']} | dice {summary['dice']:.4f} | iou {summary['iou']:.4f} | "
            f"hd95 {summary['hd95']:.2f} | acc {summary['accuracy']:.4f} | "
            f"sen {summary['sensitivity']:.4f} | spe {summary['specificity']:.4f} | "
            f"loss {summary['loss']:.4f} | {time.time() - t0:.1f}s")

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log(f"结果已保存: {output_dir / 'results.json'}")
    log(f"输出目录: {output_dir}")
    log.close()


if __name__ == "__main__":
    main()
