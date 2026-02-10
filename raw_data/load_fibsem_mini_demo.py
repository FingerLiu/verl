#!/usr/bin/env python3
"""从 HuggingFace fingerliu/fibsem_mini 读取一条记录并展示（图像 + problem + answer）。"""

import argparse
import json

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description="读取并展示 fibsem_mini 的一条记录")
    parser.add_argument(
        "--repo",
        type=str,
        default="fingerliu/fibsem_mini",
        help="HuggingFace 数据集 repo_id",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=("train", "test"),
        help="使用的 split",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="记录索引",
    )
    parser.add_argument(
        "--save_image",
        type=str,
        default=None,
        metavar="PATH",
        help="可选：将图像保存到指定路径，不弹窗显示",
    )
    args = parser.parse_args()

    print(f"正在加载 {args.repo} ...")
    ds = load_dataset(args.repo, split=args.split)
    if args.index >= len(ds):
        print(f"索引 {args.index} 超出范围（split 共 {len(ds)} 条），使用 0")
        args.index = 0

    record = ds[args.index]
    problem = record["problem"]
    answer = record["answer"]
    images = record["images"]

    print("-" * 60)
    print(f"split={args.split}, index={args.index}")
    print("-" * 60)
    print("problem:")
    print(problem)
    print()
    print("answer (raw string):")
    print(answer)
    try:
        obj = json.loads(answer)
        print("answer (parsed JSON):")
        print(json.dumps(obj, ensure_ascii=False, indent=2))
    except json.JSONDecodeError:
        pass
    print("-" * 60)

    if not images:
        print("(无图像)")
        return

    img = images[0]
    from PIL import Image
    if not isinstance(img, Image.Image):
        if isinstance(img, dict):
            if "path" in img:
                img = Image.open(img["path"]).convert("RGB")
            elif "bytes" in img:
                from io import BytesIO
                img = Image.open(BytesIO(img["bytes"])).convert("RGB")
            else:
                raise ValueError("无法解析 image 字典")
        else:
            img = Image.open(img).convert("RGB")
    if args.save_image:
        img.save(args.save_image)
        print(f"图像已保存: {args.save_image}")
        return

    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(img)
        ax.set_title(f"{args.repo} | {args.split}[{args.index}]")
        ax.axis("off")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"无法弹窗显示图像: {e}")
        out = "fibsem_mini_demo.png"
        img.save(out)
        print(f"已保存到 {out}")


if __name__ == "__main__":
    main()
