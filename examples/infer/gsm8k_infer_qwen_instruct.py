"""
Demo: 使用 Transformers pipeline 遍历多款 Qwen Instruct 模型回答 GSM8K 风格数学题，输出标准 JSON（process + result），并汇总为完整 JSON。
"""
import json
import re
import os
import argparse
from pathlib import Path
from transformers import pipeline
from openai import OpenAI

api_key = os.getenv("OPENAI_API_KEY")

MODEL_IDS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
]

FINE_TUNED_MODEL_PATHS = [
    # "outputs/verl_grpo_example_gsm8k/qwen3_2b_grpo-lora-20260210.101412/checkpoints/epoch=1-step=1250.safetensors",
    "/data/codes/verl/outputs/verl_grpo_example_gsm8k/qwen3_2b_grpo-lora-merged-20260210.183321/global_step_58_hf_merged"
]

# 首云 models as baseline
SHOUYUN_MODELS = [
    "Vendor2/Gemini-2.5-Flash",
    "Vendor2/Gemini-3-Pro",
]

QUESTION = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?"
)

QUESTION_PROMPT = (
    f"{QUESTION}\n\n"
    "请用 JSON 格式回答，只输出一个 JSON 对象，不要用 markdown 代码块（不要用 ```json 包裹）。"
    "包含两个字段：\n"
    '- "process"：你的推理与计算步骤（字符串）\n'
    '- "result"：最终答案，只填数字或简短结论（字符串，例如 "72"）'
)


def parse_model_output(raw: str) -> dict:
    """从模型原始输出中解析出 process 和 result，不保留 markdown 包裹，按 JSON 解析。"""
    out = {"process": "", "result": ""}
    s = raw.strip()
    # 去掉 markdown 代码块包裹，只解析内部 JSON
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s)
    if m:
        s = m.group(1).strip()
    # 先尝试直接 JSON 解析
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            out["process"] = str(obj.get("process", "") or "")
            v = obj.get("result", "")
            out["result"] = str(v) if v is not None else ""
        return out
    except json.JSONDecodeError:
        pass
    # JSON 解析失败时（如 result 被写成 48 + 24 = 72）用正则抽取
    process_m = re.search(r'"process"\s*:\s*"((?:[^"\\]|\\.)*)"', s)
    if process_m:
        out["process"] = process_m.group(1).replace("\\n", "\n").replace('\\"', '"')
    result_m = re.search(r'"result"\s*:\s*"([^"]*)"', s)
    if result_m:
        out["result"] = result_m.group(1).strip()
    else:
        result_m = re.search(r'"result"\s*:\s*([^,\n}\]]+)', s)
        if result_m:
            out["result"] = result_m.group(1).strip().strip('"')
    if not out["process"] and not out["result"]:
        out["process"] = raw
    return out


def run_infer(model_id: str) -> dict:
    """加载模型并推理，返回标准结构 {"process": str, "result": str}。"""
    try:
        pipe = pipeline(
            "image-text-to-text",
            model=model_id,
            device_map="auto",
            trust_remote_code=True,
        )
        messages = [{"role": "user", "content": QUESTION_PROMPT}]
        prompt = pipe.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        out = pipe(
            prompt,
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=pipe.tokenizer.eos_token_id,
        )
        raw_out = out[0]
        # pipeline 可能返回 dict（含 input_text / generated_text）或纯字符串
        if isinstance(raw_out, dict):
            full_text = raw_out.get("generated_text", "")
            input_text = raw_out.get("input_text", "")
            if input_text and full_text.startswith(input_text):
                answer = full_text[len(input_text) :].strip()
            else:
                answer = full_text.strip()
        else:
            answer = raw_out[len(prompt) :].strip()
        return parse_model_output(answer or "")
    except Exception as e:
        return {"process": "", "result": f"(error) {e!r}"}


def is_hf_model_dir(path: Path) -> bool:
    """判断目录是否可被 from_pretrained 直接加载。"""
    if not path.is_dir():
        return False
    has_config = (path / "config.json").exists()
    has_weights = any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin"))
    return has_config and has_weights


def normalize_local_model_path(path_str: str) -> str:
    """
    将用户给定路径规整到可直接推理的目录。
    常见场景：
    - 已是 HF 目录：xxx/config.json + safetensors
    - 给的是 global_step_xx：需要尝试下钻到 actor 或 actor/huggingface
    """
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        p = Path.cwd() / p
    p = p.resolve()

    candidates = [
        p,
        p / "actor",
        p / "actor" / "huggingface",
    ]
    for c in candidates:
        if is_hf_model_dir(c):
            return str(c)

    # 若检测到 FSDP 分片 checkpoint，但尚未 merge 成 HF 权重，直接给出明确错误提示
    has_fsdp_shard = any((p / "actor").glob("model_world_size_*_rank_*.pt")) if (p / "actor").exists() else False
    if has_fsdp_shard:
        raise ValueError(
            "检测到 FSDP 分片 checkpoint（model_world_size_*_rank_*.pt）。"
            "请先执行：python -m verl.model_merger merge --backend fsdp "
            f"--local_dir {str((p / 'actor'))} --target_dir <merged_hf_dir>，"
            "然后把 <merged_hf_dir> 放到 FINE_TUNED_MODEL_PATHS。"
        )

    raise ValueError(
        f"路径 {p} 不是可直接加载的 HuggingFace 模型目录。"
        "当前目录下未找到可用权重文件（*.safetensors 或 pytorch_model*.bin）。"
    )

def run_infer_shouyun(model_id: str) -> dict:
    client = OpenAI(
        api_key=api_key,  # your api token
        base_url="https://api.gpugeek.com/v1",  # endpoint
    )

    response = client.chat.completions.create(
        model=model_id,
        stream=False,
        max_tokens=4096,
        messages=[{"role": "user", "content": QUESTION_PROMPT}],
        temperature=0.0,
    )
    content = response.choices[0].message.content
    return parse_model_output(content)

def main():
    parser = argparse.ArgumentParser(description="GSM8K 单题推理：基座模型 vs 微调模型")
    parser.add_argument(
        "--question",
        type=str,
        default=QUESTION,
        help="自定义问题文本；不传则使用脚本内置 QUESTION",
    )
    parser.add_argument(
        "--only_base",
        action="store_true",
        help="仅跑 MODEL_IDS（不跑 FINE_TUNED_MODEL_PATHS）",
    )
    parser.add_argument(
        "--only_finetuned",
        action="store_true",
        help="仅跑 FINE_TUNED_MODEL_PATHS（不跑 MODEL_IDS）",
    )
    args = parser.parse_args()

    if args.only_base and args.only_finetuned:
        raise ValueError("--only_base 和 --only_finetuned 不能同时设置")

    question = args.question
    question_prompt = (
        f"{question}\n\n"
        "请用 JSON 格式回答，只输出一个 JSON 对象，不要用 markdown 代码块（不要用 ```json 包裹）。"
        "包含两个字段：\n"
        '- "process"：你的推理与计算步骤（字符串）\n'
        '- "result"：最终答案，只填数字或简短结论（字符串，例如 "72"）'
    )

    print("Question:", question)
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
                results[key] = {"process": "", "result": f"(error) {e}"}
                print(f"[skip] {key}")
                print(f"    result: {results[key]['result']}\n")

    global QUESTION_PROMPT
    QUESTION_PROMPT = question_prompt
    for i, (kind, show_name, load_name) in enumerate(eval_targets, 1):
        key = f"[{kind}] {show_name}"
        print(f"[{i}/{len(eval_targets)}] {key} ...")
        one = run_infer(load_name)
        results[key] = one
        print(f"    result: {one['result']}\n")
        
    print("--------------------------------")
        
    # for i, model_id in enumerate(SHOUYUN_MODELS, 1):
    #     print(f"[{i}/{len(SHOUYUN_MODELS)}] {model_id} ...")
    #     one = run_infer_shouyun(model_id)
    #     results[model_id] = one
    #     print(f"    result: {one['result']}\n")
    full = {"question": question, "results": results}
    
    
    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
