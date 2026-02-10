# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Preprocess the fibsem_mini dataset to parquet format (same schema as geo3k for GRPO).
Output: data/fibsem_mini/train.parquet, data/fibsem_mini/test.parquet.
可在构建时对图片做缩放，避免训练时 prompt（图+文）超长被过滤。
"""

import argparse
import os
from io import BytesIO

import datasets
from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default=None)
    parser.add_argument("--hdfs_dir", default=None)
    parser.add_argument(
        "--local_dataset_path",
        default=None,
        help="Local path to the dataset (e.g. parquet dir or HF cache), or leave empty to load from Hub.",
    )
    parser.add_argument(
        "--local_save_dir",
        default="data/fibsem_mini",
        help="Directory to save train.parquet and test.parquet (GRPO format like geo3k).",
    )
    parser.add_argument(
        "--max_size",
        type=int,
        default=336,
        help="图片最长边上限（像素），与 build_fibsem_mini.py 一致；0 表示不缩放。默认 336 的估算见脚本内注释。",
    )
    args = parser.parse_args()
    local_dataset_path = args.local_dataset_path

    # max_size 默认 336 的估算（Qwen2-VL / Qwen3-VL）:
    # 视觉 encoder 输出 grid 经 spatial_merge_size=2 后，约 (H/28)*(W/28) 个 image token（patch 14 + merge 2）。
    # 336×336 → 约 12×12 = 144 image tokens；512×512 → 约 18×18 ≈ 324。文本约 100–250 tokens。
    # 144 + 200 ≈ 344 < 768，故 336 在 max_prompt_length=768 下较安全。若仍超长可改为 224 或提高 max_prompt_length。
    data_source = "fingerliu/fibsem_mini"
    max_size = None if args.max_size <= 0 else args.max_size

    def _to_pil(img):
        if isinstance(img, Image.Image):
            return img.convert("RGB")
        if isinstance(img, dict):
            if "bytes" in img:
                return Image.open(BytesIO(img["bytes"])).convert("RGB")
            if "path" in img:
                return Image.open(img["path"]).convert("RGB")
        raise TypeError(f"Unsupported image type: {type(img)}")

    def resize_image(img, _ms=max_size):
        pil = _to_pil(img)
        w, h = pil.size
        if _ms is not None and max(w, h) > _ms:
            ratio = _ms / max(w, h)
            new_w, new_h = int(round(w * ratio)), int(round(h * ratio))
            pil = pil.resize((new_w, new_h), Image.Resampling.LANCZOS)
        return pil

    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path)
    else:
        dataset = datasets.load_dataset(data_source)

    train_dataset = dataset["train"]
    test_dataset = dataset["test"]

    instruction_following = (
        "请直接输出一个 JSON 对象，包含 action、params（x, y, z）和 reason 三个字段，不要用 markdown 代码块包裹。"
    )
    # RLHFDataset._build_messages 要求：有 images 时，content 里必须包含 <image> 占位符，且个数与 len(images) 一致
    image_placeholder = "<image>"

    def make_map_fn(split, _max_size, _resize_image):
        def process_fn(example, idx):
            problem = example.pop("problem")
            # 先放占位符再放文本，与 VL 常见格式一致；否则 assert image_offset == len(images) 会报错
            prompt = image_placeholder + "\n\n" + problem + " " + instruction_following
            answer = example.pop("answer")
            images = example.pop("images")
            if _max_size is not None:
                images = [_resize_image(img) for img in images]

            data = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "images": images,
                "ability": "vision",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer,
                    "question": problem,
                },
            }
            # print(data)
            return data

        return process_fn

    # num_proc=None 在主进程执行，避免子进程里闭包未序列化导致 NameError
    train_dataset = train_dataset.map(
        function=make_map_fn("train", max_size, resize_image), with_indices=True, num_proc=None
    )
    test_dataset = test_dataset.map(
        function=make_map_fn("test", max_size, resize_image), with_indices=True, num_proc=None
    )

    hdfs_dir = args.hdfs_dir
    local_save_dir = args.local_dir
    if local_save_dir is not None:
        print("Warning: Argument 'local_dir' is deprecated. Please use 'local_save_dir' instead.")
    else:
        local_save_dir = args.local_save_dir

    os.makedirs(local_save_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(local_save_dir, "train.parquet"))
    test_dataset.to_parquet(os.path.join(local_save_dir, "test.parquet"))
    print(f"Saved train.parquet and test.parquet to {local_save_dir}")

    if hdfs_dir is not None:
        try:
            from verl.utils.hdfs_io import copy, makedirs
            makedirs(hdfs_dir)
            copy(src=local_save_dir, dst=hdfs_dir)
        except ImportError:
            print("HDFS copy skipped: verl.utils.hdfs_io not available. Copy manually if needed.")
