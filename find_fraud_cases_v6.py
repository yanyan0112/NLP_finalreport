import json
import re
from pathlib import Path
from typing import Any, Dict, List

# === 你要掃描的總資料夾 ===
ROOT_DIR = r"D:\資料\大學\專題\202602--(20260416Update)\202602"

# === 輸出檔基本名稱與分檔大小 ===
BASE_OUTPUT_NAME = "fraud_cases_v6"  # 會輸出 fraud_cases_v6-1.jsonl, -2.jsonl, ...
CHUNK_SIZE = 2500

# === 詐欺相關關鍵字/法條（用在內文） ===
fraud_pattern = re.compile(
    r"(詐欺|詐騙|刑法第\s*339條(?:之[一二三四五六七八九123456789])?|三人以上共同詐欺取財罪)"
)

# === 標題裡判斷「詐欺案由」用的 pattern ===
fraud_title_pattern = re.compile(r"(詐欺|加重詐欺|詐欺等)")

# facts_section 內容最小長度（避免只抓到一兩句廢話）
MIN_FACTS_LEN = 30


def load_json(file_path: Path) -> Dict[str, Any]:
    with file_path.open("r", encoding="utf-8") as f:
        return json.load(f)


# ---------- 判斷是否為刑事詐欺案件 ----------

def is_criminal_case(data: Dict[str, Any]) -> bool:
    """
    用裁判書第一行的「刑事判決／刑事裁定」來判斷是不是刑事案件。
    """
    full = str(data.get("JFULL", "") or "")
    if not full:
        return False
    first_line = full.splitlines()[0]
    return "刑事" in first_line


def is_fraud_case(data: Dict[str, Any]) -> bool:
    """
    只留下「刑事詐欺」：
    1. 若案由（JTITLE）本身含有「詐欺」關鍵字 -> 直接視為詐欺案
    2. 否則，必須同時：
       - 是刑事案件
       - 且全文或標題中出現詐欺相關法條／關鍵字
    """
    title = str(data.get("JTITLE", "") or "")
    full = str(data.get("JFULL", "") or "")

    if fraud_title_pattern.search(title):
        return True

    if not is_criminal_case(data):
        return False

    return bool(fraud_pattern.search(title) or fraud_pattern.search(full))


# ---------- 文本清理與欄位抽取 ----------

def smart_space_clean(text: str) -> str:
    """
    智能處理空白：
    - 統一換行
    - 刪除全形空白 U+3000
    - 移除「兩邊都是中文」的半形空白：被 告 -> 被告
    - 其他位置把連續空白壓成一個空白
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u3000", "")

    lines = text.split("\n")
    new_lines = []
    for line in lines:
        line = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', line)
        line = re.sub(r'[ \t]+', ' ', line).strip()
        if line:
            new_lines.append(line)

    return "\n".join(new_lines)


def clean_text(text: str) -> str:
    return smart_space_clean(text)


def extract_court(full_text: str) -> str:
    """
    取第一行當作法院名稱，並去掉「刑事判決／刑事裁定」等尾巴。
    """
    if not full_text:
        return ""

    first_line = full_text.splitlines()[0]
    first_line = first_line.replace("\u3000", "").strip()
    first_line = re.sub(r"(刑事|民事|行政)?(判決|裁定).*", "", first_line)
    return first_line.strip()


def _extract_by_pattern(text: str, pattern: str) -> str:
    """
    依給定 regex pattern 擷取內容，若長度不足 MIN_FACTS_LEN 則視為無效。
    """
    m = re.search(pattern, text, flags=re.S)
    if not m:
        return ""
    part = m.group(1)
    cleaned = clean_text(part)
    return cleaned if len(cleaned) >= MIN_FACTS_LEN else ""


def extract_facts_section(full_text: str) -> str:
    """
    依優先順序擷取「事實／犯罪事實」內容：

    1. (優先) 犯罪事實區塊：
       - (一、)犯罪事實、壹、犯罪事實 等
    2. 「事實」 -> 「理由」
    3. 「事實及理由 / 事實與理由 / 事實和理由」
    4. (fallback) 「理由」標題之後到「本院認為／據上／中華民國」等
    """

    if not full_text:
        return ""

    # 保留原始換行，但先去掉全形空白，讓 pattern 比較好對
    text = full_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", "")

    # 1. 犯罪事實區塊（包含前置編號：一、犯罪事實／壹、犯罪事實）
    crime_facts_pattern = (
        r"(?:^|\n)\s*"
        r"(?:[一二三四五六七八九十壹貳參肆伍陸柒捌玖拾]+[、\.．]?\s*)?"
        r"犯罪事實[：:\s]*\n+(.*?)(?="
        r"\n\s*(?:"
        r"[一二三四五六七八九十壹貳參肆伍陸柒捌玖拾]+[、\.．]?\s*"
        r"(?:理由|證據|量刑|科刑|程序|事實及理由|論罪|罪名)"
        r"|理\s*由|罪\s*名|量\s*刑|本\s*院\s*認\s*為|據\s*上|中\s*華\s*民\s*國"
        r")|\Z)"
    )
    result = _extract_by_pattern(text, crime_facts_pattern)
    if result:
        return result

    # 2. 傳統「事實」 -> 「理由」
    facts_to_reason_pattern = (
        r"事\s*實[：:\s]*\n?(.*?)(?:\n\s*理\s*由|\n[一二三四五六七八九十]+、?理\s*由)"
    )
    result = _extract_by_pattern(text, facts_to_reason_pattern)
    if result:
        return result

    # 3. 「事實及理由 / 事實與理由 / 事實和理由」
    facts_and_reason_pattern = r"事\s*實\s*[及與和]\s*理\s*由[：:\s]*\n?(.*)"
    m = re.search(facts_and_reason_pattern, text, flags=re.S)
    if m:
        part = m.group(1)
        stop = re.search(
            r"\n\s*本\s*院\s*認\s*為|\n\s*據\s*上|\n\s*中\s*華\s*民\s*國",
            part,
            flags=re.S,
        )
        if stop:
            part = part[: stop.start()]
        cleaned = clean_text(part)
        if len(cleaned) >= MIN_FACTS_LEN:
            return cleaned

    # 4. fallback：「理由」段落（上訴案常只有理由，沒有獨立事實）
    reason_pattern = r"理\s*由[：:\s]*\n?(.*)"
    m = re.search(reason_pattern, text, flags=re.S)
    if m:
        part = m.group(1)
        stop = re.search(
            r"\n\s*本\s*院\s*認\s*為|\n\s*據\s*上|\n\s*中\s*華\s*民\s*國",
            part,
            flags=re.S,
        )
        if stop:
            part = part[: stop.start()]
        cleaned = clean_text(part)
        if len(cleaned) >= MIN_FACTS_LEN:
            return cleaned

    # 全部失敗就空字串
    return ""


def infer_verdict(full_text: str) -> str:
    """
    粗略推判判決結果：
    - 有「無罪」且沒有明顯刑罰字樣 -> 無罪
    - 有「處有期徒刑／處拘役／科罰金」 -> 有罪
    - 其他（多半是裁定） -> 其他
    """
    if not full_text:
        return "其他"

    text = clean_text(full_text)

    if "無罪" in text and not any(
        kw in text for kw in ("處有期徒刑", "處拘役", "科罰金", "應執行有期徒刑")
    ):
        return "無罪"

    if any(kw in text for kw in ("處有期徒刑", "處拘役", "科罰金", "應執行有期徒刑")):
        return "有罪"

    return "其他"


def build_case_record(data: Dict[str, Any], file_path: Path) -> Dict[str, Any]:
    full_text_raw = str(data.get("JFULL", "") or "")
    full_text_clean = clean_text(full_text_raw)
    facts_section = extract_facts_section(full_text_raw)

    record: Dict[str, Any] = {
        # 原始資料
        "case_id": str(data.get("JID", "") or ""),
        "court": extract_court(full_text_raw),
        "judgment_date": str(data.get("JDATE", "") or ""),
        "case_type": str(data.get("JTITLE", "") or ""),
        "verdict": infer_verdict(full_text_raw),

        # 各處理階段
        "full_text": full_text_clean,
        "facts_section": facts_section,
        "crime_facts": None,
        "rewritten_text": None,

        # NER
        "entities": None,

        # 分析結果
        "embedding": None,
        "cluster_id": None,

        # trace
        "source_file": file_path.name,
        "source_path": str(file_path.resolve()),
    }

    return record


# ---------- 分檔寫出 ----------

def write_chunks(records: List[Dict[str, Any]]) -> None:
    """
    將 records 依 CHUNK_SIZE 分成多個 jsonl 檔：
    fraud_cases_v6-1.jsonl, fraud_cases_v6-2.jsonl, ...
    """
    total = len(records)
    if total == 0:
        print("沒有可輸出的詐欺案件。")
        return

    num_parts = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"總共 {total} 筆，將分成 {num_parts} 個 jsonl 檔，每檔最多 {CHUNK_SIZE} 筆。")

    for part_idx in range(num_parts):
        start = part_idx * CHUNK_SIZE
        end = min(start + CHUNK_SIZE, total)
        output_path = f"{BASE_OUTPUT_NAME}-{part_idx + 1}.jsonl"

        with open(output_path, "w", encoding="utf-8") as f:
            for rec in records[start:end]:
                f.write(json.dumps(rec, ensure_ascii=False))
                f.write("\n")

        print(f"  -> 已輸出 {output_path}，包含第 {start + 1} ~ {end} 筆")


# ---------- main ----------

def main():
    root = Path(ROOT_DIR)

    if not root.exists():
        print(f"找不到資料夾：{root.resolve()}")
        return

    json_files: List[Path] = list(root.rglob("*.json"))

    if not json_files:
        print("找不到任何 JSON 檔案。")
        return

    records: List[Dict[str, Any]] = []
    error_files: List[str] = []

    for file_path in json_files:
        try:
            data = load_json(file_path)
            if is_fraud_case(data):
                record = build_case_record(data, file_path)
                records.append(record)
        except Exception as e:
            error_files.append(f"{file_path} | {e}")

    print("=" * 80)
    print("詐欺案件篩選結果（v6）")
    print("=" * 80)
    print(f"共找到 {len(records)} 筆詐欺相關案件，開始分檔寫出...")
    write_chunks(records)

    if error_files:
        print("\n以下檔案讀取失敗：")
        for msg in error_files:
            print("- ", msg)


if __name__ == "__main__":
    main()