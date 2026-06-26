# 詐欺判決書分析系統

以台灣法院裁判書公開資料為基礎，自動篩選詐欺刑事案件、進行 NER 標注，並透過 SBERT 向量嵌入、Affinity Propagation 分群與 FAISS ANN 近似搜尋，歸納詐欺犯罪手法樣態。

---

## 目錄

- [專案概覽](#專案概覽)
- [Pipeline 流程](#pipeline-流程)
- [檔案結構](#檔案結構)
- [環境需求](#環境需求)
- [安裝方式](#安裝方式)
- [使用說明](#使用說明)
- [輸出格式說明](#輸出格式說明)
- [參數調整](#參數調整)

---

## 專案概覽

本系統將裁判書原始 JSON 資料，經由三個主要階段處理：

1. **篩選與清理**：從大量裁判書中找出刑事詐欺案件，擷取「犯罪事實」欄位並清理文本。
2. **NER 標注**：以微調後的 Gemma2 模型（`jslin09/gemma2-2b-ner`）批次標注犯罪事實中的法律構成要件要素。
3. **向量分析**：使用 SBERT 將案件嵌入為向量，以 FAISS 建立 ANN 索引供相似案例搜尋，並以 Affinity Propagation 自動歸納詐欺手法群集。

---

## Pipeline 流程

```
原始裁判書 JSON
        │
        ▼
find_fraud_cases_v6.py
  - 過濾刑事詐欺案件
  - 擷取犯罪事實段落
  - 文本清理（全形空白、中文字間空格等）
  - 輸出: fraud_cases_v6-{n}.jsonl
        │
        ▼
run_lener_batch_v2.py
  - 載入 Gemma2 NER 模型
  - 批次推論，標注構成要件要素
  - 輸出: fraud_cases_v6-{n}_lener_v2.jsonl
        │
        ▼
run_analysis.py (CrimePatternAnalyzer)
  - SBERT 向量嵌入
  - FAISS ANN 索引建立與相似案例搜尋
  - Affinity Propagation 分群
  - t-SNE 視覺化
```

---

## 檔案結構

```
.
├── find_fraud_cases_v6.py       # 步驟一：從原始資料篩選詐欺案件
├── run_lener_batch_v2.py        # 步驟二：批次 NER 標注
├── run_analysis.py              # 步驟三：向量嵌入、分群、搜尋
├── fraud_cases_v6-1.jsonl       # (執行後產生) 篩選結果
├── fraud_cases_v6-1_lener_v2.jsonl  # (執行後產生) NER 標注結果
└── README.md
```

---

## 環境需求

- Python 3.10+
- CUDA（建議；CPU 亦可執行，但推論速度較慢）

主要相依套件：

| 套件 | 用途 |
|------|------|
| `transformers` | 載入 Gemma2 NER 模型 |
| `torch` | 深度學習後端 |
| `sentence-transformers` | SBERT 向量嵌入 |
| `faiss-cpu` / `faiss-gpu` | ANN 近似最近鄰搜尋 |
| `scikit-learn` | Affinity Propagation 分群、t-SNE |
| `pandas` / `matplotlib` / `seaborn` | 結果視覺化 |

---

## 安裝方式

```bash
pip install transformers torch sentence-transformers faiss-cpu \
            scikit-learn pandas matplotlib seaborn tabulate
```

若有 GPU 環境，可將 `faiss-cpu` 替換為 `faiss-gpu`。

---

## 使用說明

### 步驟一：篩選詐欺案件

編輯 `find_fraud_cases_v6.py` 中的參數：

```python
ROOT_DIR = r"你的裁判書資料夾路徑"   # 遞迴掃描此目錄下所有 .json
BASE_OUTPUT_NAME = "fraud_cases_v6"  # 輸出檔名前綴
CHUNK_SIZE = 2500                    # 每個 .jsonl 的最大筆數
```

執行：

```bash
python find_fraud_cases_v6.py
```

輸出為 `fraud_cases_v6-1.jsonl`、`fraud_cases_v6-2.jsonl`……依資料量自動分檔。

---

### 步驟二：批次 NER 標注

編輯 `run_lener_batch_v2.py` 中的參數：

```python
INPUT_FILES = [
    "fraud_cases_v6-1.jsonl",
    # "fraud_cases_v6-2.jsonl",  # 視需要取消註解
]
MAX_NEW_TOKENS = 300  # 顯存不足時可調低
```

執行：

```bash
python run_lener_batch_v2.py
```

模型會自動從 Hugging Face 下載 `jslin09/gemma2-2b-ner`（首次執行需要網路）。  
輸出為 `fraud_cases_v6-1_lener_v2.jsonl`，每筆紀錄新增三個欄位：`lener_output`、`lener_element`、`crime_facts`。

---

### 步驟三：向量分析

`run_analysis.py` 提供 `CrimePatternAnalyzer` 類別，可直接匯入使用：

```python
from run_analysis import CrimePatternAnalyzer

# 載入你的 crime_facts 清單
crime_facts = [...]   # list[str]

analyzer = CrimePatternAnalyzer()
analyzer.build_index(crime_facts)

# 相似案例搜尋
results = analyzer.search_similar_cases("假冒客服詐騙投資", top_k=5)

# Affinity Propagation 分群
clusters = analyzer.cluster_patterns_ap(damping=0.95, preference_percentile=85.0)

# t-SNE 視覺化
analyzer.visualize_results(clusters)
```

直接執行檔案可跑內建的 mock 資料範例：

```bash
python run_analysis.py
```

---

## 輸出格式說明

每筆 JSONL 紀錄包含以下欄位：

| 欄位 | 說明 |
|------|------|
| `case_id` | 裁判書 JID |
| `court` | 法院名稱 |
| `judgment_date` | 裁判日期 |
| `case_type` | 案由（JTITLE） |
| `verdict` | 推判結果（有罪 / 無罪 / 其他） |
| `full_text` | 清理後的全文 |
| `facts_section` | 擷取的犯罪事實段落 |
| `crime_facts` | NER 標注後的犯罪事實（由 `run_lener_batch_v2.py` 填入） |
| `lener_output` | 模型完整輸出（原始） |
| `lener_element` | 構成要件要素區塊 |
| `source_file` | 來源檔名 |

### NER 標籤說明

| 標籤 | 意義 |
|------|------|
| `[LEO_SOC]` | 行為主體（犯罪者） |
| `[LEO_VIC]` | 被害人 |
| `[LEO_ACT]` | 詐欺行為 |
| `[LEO_SLE]` | 施用詐術內容 |
| `[LEO_CAU]` | 因果關係 |
| `[LEO_ROH]` | 財產損害 |
| `[LEO_ATP]` | 不法意圖 |

---

## 參數調整

**`run_lener_batch_v2.py`**

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `MAX_NEW_TOKENS` | `300` | 模型最大生成 token 數，顯存不足時調低 |
| 文字截斷長度 | `1500` 字 | 避免超過模型 context window |

**`run_analysis.py` — `cluster_patterns_ap()`**

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `damping` | `0.8` | AP 阻尼係數（0.5–1.0），較高值有助避免震盪 |
| `preference_percentile` | `80.0` | 相似度矩陣的百分位數，數值越高分群越細緻 |
