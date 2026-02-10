#!/usr/bin/env python3
# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# 基于 raw_data/track_needle 构造 fibsem_mini 数据集，格式对齐 hiyouga/geometry3k。
# 任务：根据 SEM 图像将 needle 移动到保护垫左侧（屏幕中央左侧 10 像素）。
# 答案格式：function call JSON { "action", "params", "reason" }。

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image
from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value


def parse_needle_xy(txt_path: str) -> list[tuple[float, float]]:
    """解析 sem_needle_xy.txt，返回除表头外每行的 (x, y) 列表，索引 i 对应 sem_{i:03d}.png。"""
    rows = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                rows.append((float(parts[0]), float(parts[1])))
    return rows


def build_fibsem_mini(
    raw_dir: str,
    out_dir: str,
    max_size: int | None = 512,
    train_ratio: float = 0.8,
) -> DatasetDict:
    """
    构造 fibsem_mini 数据集。
    - raw_dir: 含 sem_000.png ~ sem_099.png 和 sem_needle_xy.txt 的目录
    - out_dir: 输出目录，会写入 images 子目录（可选压缩后的图）和 dataset
    - max_size: 若不为 None，将图像短边缩放到不超过此值，便于 Qwen3-VL 等训练；None 表示不缩放
    - train_ratio: 训练集比例，其余为 test
    """
    raw_path = Path(raw_dir)
    xy_path = raw_path / "sem_needle_xy.txt"
    if not xy_path.exists():
        raise FileNotFoundError(f"needle 坐标文件不存在: {xy_path}")

    needle_xy = parse_needle_xy(str(xy_path))
    n = len(needle_xy)
    if n == 0:
        raise ValueError("sem_needle_xy.txt 无有效数据行")

    images_out = Path(out_dir) / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    problem_template = (
        "根据当前 FIB-SEM 的 SEM 图像，将 needle（针）移动到位于图像正中央的长方形保护垫的左侧，"
        "即目标位置为屏幕中央向左偏移 10 个像素。请给出需要执行的 move_needle 动作的 JSON：包含 action、params（x, y, z）和 reason。"
    )

    records = []
    for i in range(n):
        img_name = f"sem_{i:03d}.png"
        img_path = raw_path / img_name
        if not img_path.exists():
            continue

        pil = Image.open(img_path).convert("RGB")  # 灰度转 RGB 便于通用 VL 模型
        w, h = pil.size
        ratio = 1.0
        if max_size is not None and max(w, h) > max_size:
            ratio = max_size / max(w, h)
            new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
            pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
            w, h = pil.size

        # 目标：保护垫在正中央，左侧 10 像素 => (cx - 10, cy)
        cx, cy = w / 2.0, h / 2.0
        target_x = round(cx - 10.0, 1)
        target_y = round(cy, 1)
        target_x = max(0, min(w, target_x))
        target_y = max(0, min(h, target_y))

        # 当前 needle 坐标：若已缩放则换算到当前图像坐标系
        cur_x = needle_xy[i][0] * ratio
        cur_y = needle_xy[i][1] * ratio

        reason = (
            f"当前 needle 位于 ({round(cur_x, 1)}, {round(cur_y, 1)})，"
            f"需移动到保护垫左侧，目标坐标为 ({target_x}, {target_y})。"
        )
        answer_obj = {
            "action": "move_needle",
            "params": {"x": target_x, "y": target_y, "z": 0},
            "reason": reason,
        }
        answer_str = json.dumps(answer_obj, ensure_ascii=False)

        out_img_name = f"sem_{i:03d}.png"
        out_img_path = images_out / out_img_name
        pil.save(out_img_path)

        # 传 PIL 而非路径，这样 push_to_hub 时 Parquet 内嵌图片字节，HF Dataset Viewer 才能正常显示
        records.append({
            "images": [pil],
            "problem": problem_template,
            "answer": answer_str,
        })

    features = Features({
        "images": Sequence(HFImage()),
        "problem": Value("string"),
        "answer": Value("string"),
    })
    full_ds = Dataset.from_list(records, features=features)

    split_idx = int(len(records) * train_ratio)
    train_ds = full_ds.select(range(split_idx))
    test_ds = full_ds.select(range(split_idx, len(records)))

    dataset_dict = DatasetDict({"train": train_ds, "test": test_ds})
    return dataset_dict


def main():
    parser = argparse.ArgumentParser(description="构造 fibsem_mini 数据集（格式对齐 geometry3k）")
    parser.add_argument(
        "--raw_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__)),
        help="原始数据目录，含 sem_*.png 与 sem_needle_xy.txt",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "fibsem_mini_out"),
        help="输出目录",
    )
    parser.add_argument(
        "--max_size",
        type=int,
        default=512,
        help="图像最长边上限（像素），用于压缩以适配 Qwen3-VL 等；设为 0 表示不压缩",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="训练集占比，其余为 test",
    )
    parser.add_argument(
        "--push_to_hub",
        type=str,
        default=None,
        metavar="REPO_ID",
        help="推送到 HuggingFace Hub 的 repo_id，例如 'your_username/fibsem_mini'",
    )
    parser.add_argument(
        "--save_local",
        action="store_true",
        help="同时保存为本地 parquet/目录",
    )
    args = parser.parse_args()

    max_size = None if args.max_size <= 0 else args.max_size
    dataset_dict = build_fibsem_mini(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        max_size=max_size,
        train_ratio=args.train_ratio,
    )

    if args.save_local:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        dataset_dict["train"].to_parquet(os.path.join(args.out_dir, "train.parquet"))
        dataset_dict["test"].to_parquet(os.path.join(args.out_dir, "test.parquet"))
        print(f"已保存 train/test parquet 到 {args.out_dir}")

    if args.push_to_hub:
        dataset_dict.push_to_hub(args.push_to_hub)
        print(f"已推送到 Hub: {args.push_to_hub}")
    else:
        print("未推送至 Hub，请使用 --push_to_hub YOUR_USERNAME/fibsem_mini 上传")


if __name__ == "__main__":
    main()
