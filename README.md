# Legal Contract Analysis — HK252 NLP BTL

Pipeline phân tích hợp đồng pháp lý tiếng Việt, bao gồm 3 Assignment:

- **Assignment 1**: Tách mệnh đề, NP chunking (IOB), dependency parsing
- **Assignment 2**: NER (6 loại thực thể), SRL (vai nghĩa), phân loại ý định
- **Assignment 3**: Hệ thống trả lời câu hỏi rule-based (QA)

Dữ liệu: **17 hợp đồng** tiếng Việt thuộc các lĩnh vực mua bán, lao động, xây dựng, bảo hiểm, M&A, quảng cáo... → **988 mệnh đề** sau khi tách.

---

## Cấu trúc thư mục

```text
legal-contract-analysis/
├── data/
│   ├── raw/                    # 17 hợp đồng tiếng Việt (.txt)
│   └── annotations/
│       ├── intent_gold.csv     # 988 nhãn intent (gold)
│       ├── srl_gold.jsonl      # 300 frame SRL (gold)
│       └── qa_testset.jsonl    # 25 câu hỏi test cho QA
├── src/
│   ├── parsing/                # clause_splitter, np_chunker, dep_parser
│   ├── ner/                    # baseline_ner, evaluate_ner
│   ├── srl/                    # predicate_id, rule_mapper, evaluate_srl
│   ├── intent/                 # baseline_tfidf, baseline_svm, transformer_intent, evaluate_intent
│   ├── pipeline/               # preprocess, validate_outputs
│   └── qa/                     # knowledge_base, question_parser, retriever, answer_formatter, cli, evaluate
├── models/
│   └── intent/
│       ├── tfidf_lr.pkl        # TF-IDF + Logistic Regression (tự train khi chạy pipeline)
│       ├── svm.pkl             # Linear SVM (tự train khi chạy pipeline)
│       └── phobert/            # PhoBERT fine-tuned (tự train khi chạy evaluate_intent)
├── input/
│   └── raw_contracts.txt       # Merge tất cả hợp đồng (do preprocess tạo ra)
├── output/                     # Tất cả file output (do pipeline tạo ra)
├── lib/
│   └── VnCoreNLP/              # VnCoreNLP jar + model files
├── config.yaml
├── requirements.txt
└── run_pipeline.py
```

---

## Sau khi clone — tải file thủ công

Hai thư mục sau **không có trong repo** (quá lớn) và phải tải về trước khi chạy:

### 1. VnCoreNLP — bắt buộc cho Assignment 1 & 2

Tải bản release tại: [github.com/vncorenlp/VnCoreNLP/releases](https://github.com/vncorenlp/VnCoreNLP/releases)

Giải nén và đặt đúng cấu trúc sau:

```text
lib/
└── VnCoreNLP/
    ├── VnCoreNLP-1.2.jar
    └── models/
        ├── dep/vi-dep.xz
        ├── ner/vi-ner.xz
        ├── ner/vi-pretrainedembeddings.xz
        ├── ner/vi-500brownclusters.xz
        ├── postagger/vi-tagger
        └── wordsegmenter/wordsegmenter.rdr
                         vi-vocab
```

### 2. PhoBERT weights — chỉ cần khi chạy `evaluate_intent.py`

Tải file `model.safetensors` (~515 MB) từ HuggingFace:
[huggingface.co/vinai/phobert-base](https://huggingface.co/vinai/phobert-base/resolve/main/model.safetensors)

Đặt vào:

```text
models/
└── intent/
    └── phobert/
        └── model.safetensors   ← đặt file tải về vào đây
```

> Các file config còn lại trong `models/intent/phobert/` (tokenizer, vocab, bpe.codes...) đã có sẵn trong repo.

---

## Cài đặt

**Yêu cầu**: Python 3.10+, Java 8+ (cho VnCoreNLP)

```bash
pip install -r requirements.txt
```

**Nội dung `requirements.txt`:**

```text
vncorenlp==1.0.3
transformers==4.46.3
torch==2.5.1
scikit-learn==1.5.2
seqeval==1.2.2
pandas==2.2.3
underthesea==6.8.4
pyyaml==6.0.2
tqdm==4.67.1
```

---

## Chạy pipeline (Assignment 1 & 2)

```bash
python run_pipeline.py
```

Pipeline gồm 8 bước chạy tuần tự:

| Bước            | Module                             | Output                                            |
| --------------- | ---------------------------------- | ------------------------------------------------- |
| 1. preprocess   | `src/pipeline/preprocess.py`       | `input/raw_contracts.txt`                         |
| 2. clause_split | `src/parsing/clause_splitter.py`   | `output/clauses.txt`, `output/clauses_meta.jsonl` |
| 3. np_chunk     | `src/parsing/np_chunker.py`        | `output/chunks.txt`                               |
| 4. dep_parse    | `src/parsing/dep_parser.py`        | `output/dependency.json`                          |
| 5. ner          | `src/ner/baseline_ner.py`          | `output/ner_results.json`                         |
| 6. srl          | `src/srl/rule_mapper.py`           | `output/srl_results.json`                         |
| 7. intent       | `src/intent/baseline_tfidf.py`     | `output/intent_classification.txt`                |
| 8. validate     | `src/pipeline/validate_outputs.py` | `output/pipeline_log.txt`                         |

Chạy từ một bước cụ thể:

```bash
python run_pipeline.py --from-step ner
```

Chạy riêng một số bước:

```bash
python run_pipeline.py --steps ner,srl,intent
```

---

## Evaluation (Assignment 2)

```bash
# So sánh Rule-based / TF-IDF+LR / SVM / PhoBERT
python -m src.intent.evaluate_intent

# Đánh giá NER (entity-level F1)
python -m src.ner.evaluate_ner

# Đánh giá SRL (per-role F1, frame exact match)
python -m src.srl.evaluate_srl
```

**Kết quả intent classification:**

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Rule-based | — | 0.9142 |
| TF-IDF + LR | 0.9949 | **0.9831** |
| Linear SVM | 0.9960 | 0.9802 |
| PhoBERT | 0.9595 | 0.8736 |

**Kết quả NER:** MONEY / DATE / RATE đạt F1 = 1.0; PARTY Precision = 1.0, Recall = 0.48.

**Kết quả SRL:** Predicate accuracy 79.67%; Agent F1 0.9641, Theme 0.9775, Time 0.9118; Frame exact match 91.67%.

---

## QA System — Assignment 3 (Rule-based)

### Xây dựng Knowledge Base

Chạy sau khi pipeline đã hoàn tất:

```bash
python -m src.qa.knowledge_base
# hoặc
python run_pipeline.py --steps qa_build_kb
```

Tạo ra `output/qa_knowledge_base.json` — 988 clause, mỗi entry có:
`clause_id`, `text`, `intent`, `entities`, `srl` (predicate + roles), `source_contract`.

### Chạy CLI

```bash
python -m src.qa.cli
```

| Lệnh | Mô tả |
|------|-------|
| `:help` | Hướng dẫn sử dụng |
| `:examples` | Chạy 5 câu hỏi mẫu kèm câu trả lời |
| `:stats` | Thống kê KB (số clause, phân phối intent) |
| `:debug <câu hỏi>` | Xem chi tiết parsed fields + top-5 scores |
| `:quit` | Thoát |

### Ví dụ câu hỏi

```text
Khi nào Bên B bị phạt?
Bên A có quyền gì?
Trong hợp đồng mua bán, Bên B có những quyền gì?
Bên B phải làm gì khi chấm dứt hợp đồng?
Thời hạn thanh toán là bao lâu?
Bên B có được cho thuê lại thiết bị không?
```

### Kiến trúc QA

```text
Câu hỏi
   ↓ question_parser   →  {agent, intent, contract_filter, time_query, predicate_keywords}
   ↓ retriever         →  top-K clauses (rule scoring + fallback TF-IDF)
   ↓ answer_formatter  →  câu trả lời + (Nguồn: clause #..., hợp đồng: ..., intent: ...)
```

**Scoring rules** (cộng điểm):

| Điều kiện | Điểm |
|-----------|------|
| Đúng intent | +3.0 |
| Đúng agent | +2.0 |
| Đúng hợp đồng (contract filter) | +2.5 |
| Có Time role khi hỏi thời gian | +1.5 |
| Predicate keyword match | +1.0/từ |
| Theme keyword match | +0.5/từ |
| Fallback TF-IDF (score < 1.0) | cosine × 2.0 |

### Evaluation QA

```bash
python -m src.qa.evaluate
```

**Kết quả trên 25 câu hỏi test:**

| Metric | Kết quả |
|--------|---------|
| Parse accuracy | 100% |
| Hit@1 | 96% |
| Hit@3 | 100% |
| MRR | 0.9733 |

---

## Chạy toàn bộ từ đầu

```bash
# 1. Cài dependencies
pip install -r requirements.txt

# 2. Pipeline Assignment 1 & 2
python run_pipeline.py

# 3. Xây KB cho QA
python -m src.qa.knowledge_base

# 4. (Tuỳ chọn) Evaluation
python -m src.intent.evaluate_intent
python -m src.ner.evaluate_ner
python -m src.srl.evaluate_srl
python -m src.qa.evaluate

# 5. Chạy QA chatbot
python -m src.qa.cli
```

---

## Cấu hình

Chỉnh sửa `config.yaml` để thay đổi đường dẫn:

```yaml
raw_contracts_dir: data/raw/
input_file: input/raw_contracts.txt
output_dir: output/
vncorenlp_path: lib/VnCoreNLP/
intent_model_path: models/intent/
log_file: output/pipeline_log.txt
qa:
  knowledge_base_path: output/qa_knowledge_base.json
  testset_path: data/annotations/qa_testset.jsonl
  eval_report_path: output/qa_eval_report.json
  top_k: 5
```
