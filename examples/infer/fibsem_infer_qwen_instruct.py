"""
Demo: 使用 Transformers pipeline 遍历基座与微调 Qwen VL 模型回答一条 FIB-SEM (fibsem_mini) 题，
读取方式参考 examples/data_preprocess/fibsem_mini.py，输出标准 JSON（action / params / reason），
并汇总为完整 JSON。微调模型路径处理逻辑参考 gsm8k_infer_qwen_instruct.py。
"""
import json
import re
import os
import argparse
import logging
from pathlib import Path
from io import BytesIO

import datasets
from PIL import Image
from transformers import pipeline

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

MODEL_IDS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
]

FINE_TUNED_MODEL_PATHS = [
    "outputs/verl_grpo_example_fibsem/qwen3_2b_grpo-lora-20260210.234606/global_step_2_hf_merged",
]

DATA_SOURCE = "fingerliu/fibsem_mini"

INSTRUCTION_FOLLOWING = (
    "请直接输出一个 JSON 对象，包含 action、params（x, y, z）和 reason 三个字段，不要用 markdown 代码块包裹。"
)

QUESTION = ""
QUESTION_PROMPT = ""
DEMO_IMAGES = None  # list of PIL Image or None
GROUND_TRUTH_ANSWER = ""


def _to_pil(img):
    """将 dataset 中的 image 转为 PIL.Image（与 data_preprocess/fibsem_mini.py 一致）。"""
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict):
        if "bytes" in img:
            return Image.open(BytesIO(img["bytes"])).convert("RGB")
        if "path" in img:
            return Image.open(img["path"]).convert("RGB")
    raise TypeError(f"Unsupported image type: {type(img)}")


def load_fibsem_demo(local_dataset_path=None, demo_index=0):
    """从 fibsem_mini 读取一条样本，与 data_preprocess/fibsem_mini.py 的源数据一致。"""
    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path)
    else:
        dataset = datasets.load_dataset(DATA_SOURCE)
    test_dataset = dataset["test"]
    sample = test_dataset[demo_index]
    problem = sample["problem"]
    images_raw = sample["images"]
    images = [_to_pil(im) for im in images_raw]
    answer = sample["answer"]
    return {"problem": problem, "images": images, "answer": answer}


def build_question_prompt(problem: str) -> str:
    """与 GRPO 训练时 prompt 一致：图后跟问题 + 指令。"""
    return f"{problem} {INSTRUCTION_FOLLOWING}"


def parse_model_output(raw: str) -> dict:
    """从模型原始输出解析 action / params / reason JSON；失败时返回 raw 到 reason。"""
    out = {"action": "", "params": {}, "reason": ""}
    s = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", s)
    if m:
        s = m.group(1).strip()
    start = s.find("{")
    if start == -1:
        out["reason"] = raw or ""
        return out
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                s = s[start : i + 1]
                break
    else:
        out["reason"] = raw or ""
        return out
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            out["action"] = str(obj.get("action", "") or "")
            p = obj.get("params")
            if isinstance(p, dict):
                out["params"] = {k: p.get(k) for k in ("x", "y", "z")}
            out["reason"] = str(obj.get("reason", "") or "")
        return out
    except json.JSONDecodeError:
        out["reason"] = raw or ""
        return out


def run_infer(model_id: str, prompt: str, images=None) -> dict:
    """加载模型并推理，返回 {"action", "params", "reason"}。"""
    try:
        pipe = pipeline(
            task="image-text-to-text",
            model=model_id,
            device_map="auto",
            trust_remote_code=True,
        )
        if images is not None and len(images) > 0:
            content = []
            for img in images:
                content.append({"type": "image", "image": img})
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            out = pipe(text=messages, max_new_tokens=512, do_sample=False)
        else:
            messages = [{"role": "user", "content": prompt}]
            prompt_rendered = pipe.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            out = pipe(
                prompt_rendered,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=pipe.tokenizer.eos_token_id,
            )
        raw_out = out[0]
        if isinstance(raw_out, dict):
            full_text = raw_out.get("generated_text", "")
            if isinstance(full_text, list) and full_text:
                last_msg = full_text[-1]
                c = last_msg.get("content", "")
                if isinstance(c, str):
                    full_text = c
                elif isinstance(c, list):
                    full_text = " ".join(
                        item.get("text", "") if isinstance(item, dict) else str(item) for item in c
                    )
                else:
                    full_text = str(c)
            input_text = raw_out.get("input_text", "")
            if isinstance(input_text, str) and isinstance(full_text, str) and full_text.startswith(input_text):
                answer = full_text[len(input_text) :].strip()
            else:
                answer = full_text.strip() if isinstance(full_text, str) else str(full_text).strip()
        else:
            answer = str(raw_out).strip()
        return parse_model_output(answer or "")
    except Exception as e:
        logger.error("Error: %s", e, exc_info=True)
        return {"action": "", "params": {}, "reason": f"(error) {e!r}"}


def is_hf_model_dir(path: Path) -> bool:
    """判断目录是否可被 from_pretrained 直接加载。"""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
    return has_config and has_weights


def normalize_local_model_path(path_str: str) -> str:
    """将用户给定路径规整到可直接推理的 HF 目录。"""
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()
    candidates = [p, p / "actor", p / "actor" / "huggingface"]
    for c in candidates:
        if is_hf_model_dir(c):
            return str(c)
    has_fsdp_shard = (
        any((p / "actor").glob("model_world_size_*_rank_*.pt")) if (p / "actor").exists() else False
    )
    if has_fsdp_shard:
        raise ValueError(
            "检测到 FSDP 分片 checkpoint。请先执行：python -m verl.model_merger merge --backend fsdp "
            f"--local_dir {str((p / 'actor'))} --target_dir <merged_hf_dir>，"
            "然后把 <merged_hf_dir> 放到 FINE_TUNED_MODEL_PATHS。"
        )
    raise ValueError(
        f"路径 {p} 不是可直接加载的 HuggingFace 模型目录。"
    )


def main():
    global QUESTION, QUESTION_PROMPT, DEMO_IMAGES, GROUND_TRUTH_ANSWER
    parser = argparse.ArgumentParser(description="FIB-SEM (fibsem_mini) 单条 demo 推理：基座 vs 微调")
    parser.add_argument(
        "--local_dataset_path",
        default=None,
        help="本地 dataset 路径（与 data_preprocess/fibsem_mini.py 一致）；不传则从 HuggingFace 拉取",
    )
    parser.add_argument("--demo_index", type=int, default=0, help="test 集中取第几条作为 demo")
    parser.add_argument("--only_base", action="store_true", help="仅跑 MODEL_IDS")
    parser.add_argument("--only_finetuned", action="store_true", help="仅跑 FINE_TUNED_MODEL_PATHS")
    args = parser.parse_args()

    if args.only_base and args.only_finetuned:
        raise ValueError("--only_base 和 --only_finetuned 不能同时设置")

    demo = load_fibsem_demo(local_dataset_path=args.local_dataset_path, demo_index=args.demo_index)
    QUESTION = demo["problem"]
    DEMO_IMAGES = demo["images"]
    GROUND_TRUTH_ANSWER = demo["answer"]
    QUESTION_PROMPT = build_question_prompt(QUESTION)

    print("Question:", QUESTION)
    print("Ground truth:", GROUND_TRUTH_ANSWER)
    print()

    results = {}
    eval_targets = []
    if not args.only_finetuned:
        eval_targets.extend([("base", m, m) for m in MODEL_IDS])
    if not args.only_base:
        for raw_path in FINE_TUNED_MODEL_PATHS:
            try:
                resolved = normalize_local_model_path(raw_path)
                eval_targets.append(("finetuned", raw_path, resolved))
            except Exception as e:
                key = f"[finetuned] {raw_path}"
                results[key] = {"action": "", "params": {}, "reason": f"(error) {e}"}
                print(f"[skip] {key}\n")

    for i, (kind, show_name, load_name) in enumerate(eval_targets, 1):
        key = f"[{kind}] {show_name}"
        print(f"[{i}/{len(eval_targets)}] {key} ...")
        one = run_infer(load_name, QUESTION_PROMPT, DEMO_IMAGES)
        results[key] = one
        print(f"    action: {one['action']}, params: {one['params']}")
        r = one.get("reason", "")
        print(f"    reason: {r[:200]}...\n" if len(r) > 200 else f"    reason: {r}\n")

    print("--------------------------------")
    full = {"question": QUESTION, "ground_truth": GROUND_TRUTH_ANSWER, "results": results}
    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
