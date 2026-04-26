from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.intent.baseline_tfidf import LABELS, load_intent_gold, split_train_val_test


MODEL_NAME = "vinai/phobert-base"
MAX_LENGTH = 128
BATCH_SIZE = 16
DEFAULT_EPOCHS = 5
CPU_EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42
GOLD_PATH = Path("data/annotations/intent_gold.csv")
MODEL_DIR = Path("models/intent/phobert")


class IntentDataset(Dataset):
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer: AutoTokenizer,
        max_length: int = MAX_LENGTH,
    ) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_attention_mask=True,
        )
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx], dtype=torch.long),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _label_maps() -> tuple[dict[str, int], dict[int, str]]:
    label2id = {label: idx for idx, label in enumerate(LABELS)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def _encode_labels(labels: list[str], label2id: dict[str, int]) -> list[int]:
    encoded: list[int] = []
    for label in labels:
        if label not in label2id:
            raise ValueError(f"Unknown label in gold data: {label}")
        encoded.append(label2id[label])
    return encoded


def _compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=list(range(len(LABELS))),
                average="macro",
                zero_division=0,
            )
        ),
        "per_class_f1": {},
    }
    for idx, label in enumerate(LABELS):
        metrics["per_class_f1"][label] = float(
            f1_score(
                y_true,
                y_pred,
                labels=[idx],
                average="macro",
                zero_division=0,
            )
        )
    return metrics


def _evaluate(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    criterion: nn.Module,
) -> tuple[dict[str, Any], list[int]]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels)

            total_loss += float(loss.item())
            all_preds.extend(logits.argmax(dim=-1).detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    metrics = _compute_metrics(all_labels, all_preds)
    metrics["loss"] = total_loss / max(1, len(dataloader))
    return metrics, all_preds


def _build_class_weights(
    all_labels: list[int],
    train_labels: list[int],
) -> torch.Tensor | None:
    total = len(all_labels)
    if total == 0:
        return None

    all_counts = Counter(all_labels)
    has_minor_class = any(
        (all_counts.get(idx, 0) / total) < 0.15
        for idx in range(len(LABELS))
    )
    if not has_minor_class:
        print("[INFO] transformer: class distribution >= 15% each, using standard cross-entropy.")
        return None

    print("[INFO] transformer: detected class < 15%, enabling weighted cross-entropy.")
    train_counts = Counter(train_labels)
    train_total = len(train_labels)
    weights: list[float] = []
    num_classes = len(LABELS)
    for idx in range(num_classes):
        count = train_counts.get(idx, 0)
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(train_total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32)


def train_phobert(
    gold_path: Path = GOLD_PATH,
    model_dir: Path = MODEL_DIR,
) -> dict[str, Any]:
    if not gold_path.exists():
        raise FileNotFoundError(f"Missing gold data: {gold_path.as_posix()}")

    texts, labels = load_intent_gold(gold_path)
    if len(texts) < 8:
        raise ValueError("Insufficient training data: need at least 8 labeled rows.")
    if len(set(labels)) < 2:
        raise ValueError("Need at least 2 distinct labels to train PhoBERT.")

    label2id, id2label = _label_maps()
    x_train, x_val, x_test, y_train, y_val, y_test = split_train_val_test(
        texts,
        labels,
        random_state=SEED,
    )
    y_train_ids = _encode_labels(y_train, label2id)
    y_val_ids = _encode_labels(y_val, label2id)
    y_test_ids = _encode_labels(y_test, label2id)
    y_all_ids = _encode_labels(labels, label2id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_gpu = device.type == "cuda"
    epochs = DEFAULT_EPOCHS if use_gpu else CPU_EPOCHS
    if use_gpu:
        print(f"[INFO] transformer: using GPU ({torch.cuda.get_device_name(0)}).")
    else:
        print("[WARN] transformer: GPU not available, training on CPU and limiting epochs to 3.")

    class_weights = _build_class_weights(y_all_ids, y_train_ids)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=label2id,
        id2label=id2label,
        use_safetensors=True,
    )
    model.to(device)

    train_dataset = IntentDataset(x_train, y_train_ids, tokenizer, max_length=MAX_LENGTH)
    val_dataset = IntentDataset(x_val, y_val_ids, tokenizer, max_length=MAX_LENGTH)
    test_dataset = IntentDataset(x_test, y_test_ids, tokenizer, max_length=MAX_LENGTH)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None
    )
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    best_val_macro = float("-inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            label_ids = batch["labels"].to(device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, label_ids)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())

        train_loss = running_loss / max(1, len(train_loader))
        val_metrics, _ = _evaluate(model, val_loader, device, criterion)
        print(
            f"[INFO] epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro:
            best_val_macro = float(val_metrics["macro_f1"])
            best_epoch = epoch
            model.save_pretrained(model_dir, safe_serialization=True)
            tokenizer.save_pretrained(model_dir)
            print(
                f"[INFO] transformer: saved new best checkpoint to {model_dir.as_posix()} "
                f"(epoch={epoch}, val_macro_f1={best_val_macro:.4f})"
            )

    best_model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_safetensors=True)
    best_model.to(device)
    test_metrics, _ = _evaluate(best_model, test_loader, device, criterion)

    metadata = {
        "model_name": MODEL_NAME,
        "labels": list(LABELS),
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "epochs": epochs,
            "learning_rate": LEARNING_RATE,
            "weighted_cross_entropy": class_weights is not None,
        },
        "split_sizes": {
            "train": len(x_train),
            "val": len(x_val),
            "test": len(x_test),
        },
        "best_checkpoint": {
            "path": model_dir.as_posix(),
            "epoch": best_epoch,
            "val_macro_f1": best_val_macro,
        },
        "test_metrics": test_metrics,
    }
    (model_dir / "training_meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return metadata


def main() -> int:
    _set_seed(SEED)
    result = train_phobert(gold_path=GOLD_PATH, model_dir=MODEL_DIR)
    metrics = result["test_metrics"]

    print(
        "[INFO] transformer split sizes: "
        f"train={result['split_sizes']['train']}, "
        f"val={result['split_sizes']['val']}, "
        f"test={result['split_sizes']['test']}"
    )
    print(f"[INFO] transformer model saved: {Path(result['best_checkpoint']['path']).as_posix()}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print("Per-class F1:")
    for label in LABELS:
        print(f"  {label}: {metrics['per_class_f1'][label]:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
