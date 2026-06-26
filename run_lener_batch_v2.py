import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==== 你可以依需要修改的參數 ====

MODEL_ID = "jslin09/gemma2-2b-ner"

# v6 檔案所在的檔名（相對於目前資料夾）
INPUT_FILES = [
    "fraud_cases_v6-1.jsonl",
    #"fraud_cases_v6-2.jsonl",
    #"fraud_cases_v6-3.jsonl",
    #"fraud_cases_v6-4.jsonl",
]

# 新增／更新的欄位名稱
RAW_FIELD = "lener_output"          # 存完整（去掉 prompt 後）的模型輸出
ELEMENT_FIELD = "lener_element"     # 存「構成要件要素」整段文字
CRIME_FACTS_FIELD = "crime_facts"   # 存「標註結果」整段，作為 crime_facts 原型

MAX_NEW_TOKENS = 300    # 顯存不夠可以改小一點，例如 200


# ==== 模型載入與推論 ====

def load_lener_model():
    print("開始載入 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    print("開始載入 model...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",   # 有 GPU 就會用 GPU
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    print("模型載入完成")
    print("CUDA 可用:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("使用中的 GPU:", torch.cuda.get_device_name(0))

    return tokenizer, model


def build_prompt(text: str) -> str:
    """
    把一段事實文本包成給模型的 prompt。
    """
    return (
        "請依照中華民國刑法詐欺罪構成要件，"
        "使用以下標籤標注文本中的對應內容："
        "[LEO_SOC][/LEO_SOC]、[LEO_VIC][/LEO_VIC]、[LEO_ACT][/LEO_ACT]、"
        "[LEO_SLE][/LEO_SLE]、[LEO_CAU][/LEO_CAU]、[LEO_ROH][/LEO_ROH]、[LEO_ATP][/LEO_ATP]。\n"
        "請直接輸出標註後文本，不要解釋。\n\n"
        f"{text}"
    )


def run_lener(tokenizer, model, text: str) -> str:
    """
    單筆推論：給一段文字，回傳「去掉 prompt 後」的模型輸出字串。
    """
    prompt = build_prompt(text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 把前面的 prompt 切掉，只保留模型續寫的部分
    if result.startswith(prompt):
        result = result[len(prompt):].lstrip()

    return result


# ==== 從模型輸出抽取兩個區塊 ====

def extract_element_line(output: str) -> str:
    """
    從模型輸出中抽出「構成要件要素」區塊：
    - 從「構成要件要素」之後開始
    - 一直到下一個 '#####' 或 '標註結果' 之前
    - 把所有非空行接成一行文字
    """
    key = "構成要件要素"
    if key not in output:
        return ""

    # 先切到 "構成要件要素" 後面
    part = output.split(key, 1)[1]
    # 去掉開頭的標點 / 換行
    part = part.lstrip("：: \n\r\t")

    # 若後面還有 '#####' 或 '標註結果'，在此之前截斷
    for stop_kw in ["#####", "標註結果"]:
        idx = part.find(stop_kw)
        if idx != -1:
            part = part[:idx]
            break

    # 收集非空行並接成一行
    lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
    if not lines:
        return ""

    return " ".join(lines)


def extract_lener_fact(output: str) -> str:
    """
    從模型輸出中抽出「標註結果」區塊：
    - 從 '標註結果' 之後開始
    - 一直到下一個 '#####'（如果有）之前
    - 保留原來的換行（只是去掉前後空白行）
    """
    key = "標註結果"
    if key not in output:
        return ""

    part = output.split(key, 1)[1]
    part = part.lstrip("：: \n\r\t")

    # 如果後面還有 '#####'，在那之前截斷（目前大多沒有，但保險）
    idx = part.find("#####")
    if idx != -1:
        part = part[:idx]

    # 移除頭尾空白行，保留中間原始換行
    lines = part.splitlines()
    # 去掉前面空白行
    while lines and not lines[0].strip():
        lines.pop(0)
    # 去掉最後空白行
    while lines and not lines[-1].strip():
        lines.pop()

    return "\n".join(lines).strip()


# ==== 處理 JSONL 檔案 ====

def process_file(tokenizer, model, input_path: Path, output_path: Path):
    print(f"\n開始處理檔案：{input_path}")

    total = 0
    updated = 0

    with input_path.open("r", encoding="utf-8") as fin, \
            output_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"第 {total} 行 JSON 解析失敗，略過。")
                continue

            # 優先使用 facts_section，若無則退回 full_text
            text = record.get("facts_section") or record.get("full_text") or ""
            text = str(text).strip()

            if not text:
                # 沒內容就直接寫回去（也順便把欄位補成空字串）
                record.setdefault(RAW_FIELD, "")
                record.setdefault(ELEMENT_FIELD, "")
                record.setdefault(CRIME_FACTS_FIELD, "")
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                continue

            # 太長就先截斷，避免超過模型 context（可以依需求調整）
            if len(text) > 1500:
                text = text[:1500]

            # 呼叫模型
            output = run_lener(tokenizer, model, text)
            elem_block = extract_element_line(output)
            fact_block = extract_lener_fact(output)

            record[RAW_FIELD] = output
            record[ELEMENT_FIELD] = elem_block

            # 只在原本沒有 crime_facts 時才寫入（避免覆蓋你之後手動調整）
            if not record.get(CRIME_FACTS_FIELD):
                record[CRIME_FACTS_FIELD] = fact_block

            updated += 1

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

            if total % 20 == 0:
                print(f"  已處理 {total} 筆（本檔），送模型 {updated} 筆...", end="\r", flush=True)

    print(f"\n檔案完成：{input_path.name} -> {output_path.name}，總筆數 {total}，送模型 {updated} 筆")


def main():
    tokenizer, model = load_lener_model()

    for input_filename in INPUT_FILES:
        input_path = Path(input_filename)
        if not input_path.exists():
            print(f"找不到檔案：{input_path}，略過")
            continue

        output_path = input_path.with_name(input_path.stem + "_lener_v2.jsonl")
        process_file(tokenizer, model, input_path, output_path)


if __name__ == "__main__":
    main()