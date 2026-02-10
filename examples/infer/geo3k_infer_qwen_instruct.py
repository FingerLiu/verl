"""
Demo: 使用 Transformers pipeline 遍历多款 Qwen Instruct 模型回答一条 Geometry3k 几何题，
读取方式参考 examples/data_preprocess/geo3k.py，输出标准 JSON（process + result），并汇总为完整 JSON。
"""
import json
import re
import os
import argparse
import datasets
from transformers import pipeline
from openai import OpenAI
import logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

api_key = os.getenv("OPENAI_API_KEY")

MODEL_IDS = [
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
]

# 首云 models as baseline
SHOUYUN_MODELS = [
    "Vendor2/Gemini-2.5-Flash",
    "Vendor2/Gemini-3-Pro",
]

DATA_SOURCE = "hiyouga/geometry3k"

# 一条 geo3k demo：由 load_geo3k_demo() 填充
QUESTION = ""
QUESTION_PROMPT = ""
DEMO_IMAGES = None  # list of PIL Image or None
GROUND_TRUTH_ANSWER = ""


def load_geo3k_demo(local_dataset_path=None, demo_index=0):
    """从 Geometry3k 读取一条样本，仅参考 data_preprocess/geo3k.py 的读取方式。"""
    if local_dataset_path is not None:
        dataset = datasets.load_dataset(local_dataset_path)
    else:
        dataset = datasets.load_dataset(DATA_SOURCE)
    test_dataset = dataset["test"]
    sample = test_dataset[demo_index]
    problem = sample["problem"]
    images = sample["images"]
    answer = sample["answer"]
    return {"problem": problem, "images": images, "answer": answer}


def build_question_prompt(problem: str) -> str:
    return (
        f"{problem}\n\n"
        "请用 JSON 格式回答，只输出一个 JSON 对象，不要用 markdown 代码块（不要用 ```json 包裹）。"
        "包含两个字段：\n"
        '- "process"：你的推理与计算步骤（字符串）\n'
        '- "result"：最终答案，只填数字或简短结论（字符串）'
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
    # JSON 解析失败时用正则抽取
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


def run_infer(model_id: str, prompt: str, images=None) -> dict:
    """加载模型并推理，返回标准结构 {"process": str, "result": str}。"""
    try:
        pipe = pipeline(
            task="image-text-to-text",
            model=model_id,
            device_map="auto",
            trust_remote_code=True,
        )
        if images is not None and len(images) > 0:
            # Qwen VL 需用 chat 格式，把图放在 content 里，否则 image tokens: 0 与 features 不匹配
            content = []
            for img in images:
                content.append({"type": "image", "image": img})
            content.append({"type": "text", "text": prompt})
            messages = [{"role": "user", "content": content}]
            out = pipe(text=messages, max_new_tokens=256)
        else:
            messages = [{"role": "user", "content": prompt}]
            prompt_rendered = pipe.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            out = pipe(
                prompt_rendered,
                max_new_tokens=256,
                do_sample=False,
                pad_token_id=pipe.tokenizer.eos_token_id,
            )
        raw_out = out[0]
        print("[debug] pipeline raw_out:", raw_out)
        if isinstance(raw_out, dict):
            full_text = raw_out.get("generated_text", "")
            # chat 格式时 generated_text 可能是消息列表 [{"role": "user", "content": ...}, {"role": "assistant", "content": "..."}]
            if isinstance(full_text, list) and full_text:
                first = full_text[0]
                if isinstance(first, dict) and "role" in first:
                    # 取最后一条（assistant）的 content
                    last_msg = full_text[-1]
                    c = last_msg.get("content", "")
                    if isinstance(c, str):
                        full_text = c
                    elif isinstance(c, list):
                        full_text = " ".join(
                            item.get("text", "") if isinstance(item, dict) else str(item)
                            for item in c
                        )
                    else:
                        full_text = str(c)
                else:
                    full_text = " ".join(
                        item.get("text", "") if isinstance(item, dict) else str(item)
                        for item in full_text
                    )
            print("[debug] full_text (after normalize):", repr(full_text))
            input_text = raw_out.get("input_text", "")
            if isinstance(input_text, str) and isinstance(full_text, str) and full_text.startswith(input_text):
                answer = full_text[len(input_text) :].strip()
            else:
                answer = full_text.strip() if isinstance(full_text, str) else str(full_text).strip()
        else:
            answer = str(raw_out).strip()
        print("[debug] answer (to parse):", repr(answer))
        parsed = parse_model_output(answer or "")
        print("[debug] parsed:", parsed)
        return parsed
    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return {"process": "", "result": f"(error) {e!r}"}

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
    global QUESTION, QUESTION_PROMPT, DEMO_IMAGES, GROUND_TRUTH_ANSWER
    parser = argparse.ArgumentParser(description="Geometry3k 单条 demo 推理")
    parser.add_argument(
        "--local_dataset_path",
        default=None,
        help="本地 dataset 路径（与 data_preprocess/geo3k.py 一致）；不传则从 HuggingFace 拉取",
    )
    parser.add_argument("--demo_index", type=int, default=0, help="test 集中取第几条作为 demo")
    args = parser.parse_args()

    demo = load_geo3k_demo(local_dataset_path=args.local_dataset_path, demo_index=args.demo_index)
    QUESTION = demo["problem"]
    DEMO_IMAGES = demo["images"]
    GROUND_TRUTH_ANSWER = demo["answer"]
    QUESTION_PROMPT = build_question_prompt(QUESTION)

    print("Question:", QUESTION)
    print("Ground truth:", GROUND_TRUTH_ANSWER)
    print()

    results = {}
    for i, model_id in enumerate(MODEL_IDS, 1):
        print(f"[{i}/{len(MODEL_IDS)}] {model_id} ...")
        one = run_infer(model_id, QUESTION_PROMPT, DEMO_IMAGES)
        results[model_id] = one
        print(f"    result: {one['result']}\n")

    print("--------------------------------")
    # for i, model_id in enumerate(SHOUYUN_MODELS, 1):
    #     print(f"[{i}/{len(SHOUYUN_MODELS)}] {model_id} ...")
    #     one = run_infer_shouyun(model_id)
    #     results[model_id] = one
    #     print(f"    result: {one['result']}\n")
    full = {"question": QUESTION, "ground_truth": GROUND_TRUTH_ANSWER, "results": results}
    print(json.dumps(full, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
