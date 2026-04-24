from __future__ import annotations

import datetime as _dt
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import openpyxl
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover
    torch = None
    nn = None
    Dataset = object

COMPONENTS = ["Amplifier", "Attenuator", "PhaseShifter", "PPM"]


# -----------------------------
# Excel parsing / cleaning
# -----------------------------
def _restore_excel_date(cell, header_name: str):
    value = cell.value
    if not isinstance(value, (_dt.datetime, _dt.date)):
        return value

    header = str(header_name or "").strip().lower()
    if header == "index":
        return cell.row - 1

    number_format = str(cell.number_format or "").lower()
    month = value.month
    day = value.day
    year2 = value.year % 100

    if "d-mmm" in number_format or "d/mmm" in number_format:
        return float(f"{day}.{month:02d}")
    if "mmm-yy" in number_format or "mmm/yy" in number_format or "mmm yy" in number_format:
        return float(f"{month}.{year2:02d}")
    return float(f"{day}.{month:02d}")


def _coerce_scalar(value):
    if isinstance(value, str):
        s = value.strip().replace("−", "-")
        if s == "":
            return np.nan
        try:
            return float(s)
        except ValueError:
            return s
    return value


def clean_and_load_wide_table(xlsx_path: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    wb = openpyxl.load_workbook(xlsx_path, data_only=False)
    ws = wb.active

    headers = [ws.cell(1, c).value for c in range(1, ws.max_column + 1)]
    restored_cells: List[Dict[str, Any]] = []
    rows = []

    for r in range(2, ws.max_row + 1):
        row = []
        for c, header in enumerate(headers, start=1):
            cell = ws.cell(r, c)
            original = cell.value
            value = _restore_excel_date(cell, str(header))
            if value is not original and isinstance(original, (_dt.datetime, _dt.date)):
                restored_cells.append(
                    {
                        "cell": cell.coordinate,
                        "header": header,
                        "original_excel_date": str(original),
                        "restored_value": value,
                        "number_format": cell.number_format,
                    }
                )
            row.append(_coerce_scalar(value))
        rows.append(row)

    cols = []
    seen: Dict[str, int] = {}
    for h in headers:
        name = str(h) if h is not None else "unnamed"
        seen[name] = seen.get(name, 0) + 1
        cols.append(name if seen[name] == 1 else f"{name}__{seen[name]}")

    df = pd.DataFrame(rows, columns=cols)
    for i in range(df.shape[1]):
        try:
            df.iloc[:, i] = pd.to_numeric(df.iloc[:, i], errors="coerce")
        except Exception:
            pass

    report = {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "restored_date_cells": len(restored_cells),
        "restored_examples": restored_cells[:30],
        "num_blocks_16cols": int(df.shape[1] // 16) if df.shape[1] % 16 == 0 else None,
    }
    return df, report


def validate_block_layout(df: pd.DataFrame):
    if df.shape[1] % 16 != 0:
        raise ValueError(f"Ожидалось число столбцов, кратное 16. Сейчас: {df.shape[1]}")


def get_block(df: pd.DataFrame, block_index: int) -> np.ndarray:
    start = block_index * 16
    end = start + 16
    return df.iloc[:, start:end].astype(float).to_numpy()


def _safe_mag(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    return np.sqrt(re * re + im * im)


def _safe_phase(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    return np.arctan2(im, re)


def build_features_from_block(block: np.ndarray) -> np.ndarray:
    """
    Input block shape: [T, 16] = 4 components x 4 columns.
    Returns features shape [T, C].
    We keep raw values and add magnitude/phase per each re/im pair.
    """
    block = np.asarray(block, dtype=np.float32)
    feats = [block]
    for comp_idx in range(4):
        s = comp_idx * 4
        re = block[:, s + 2]
        im = block[:, s + 3]
        mag = _safe_mag(re, im)[:, None]
        phase = _safe_phase(re, im)[:, None]
        feats.extend([mag, phase])
    x = np.concatenate(feats, axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32)


def infer_likely_component_from_block(block: np.ndarray) -> Tuple[str, Dict[str, float]]:
    block = np.asarray(block, dtype=float)
    scores: Dict[str, float] = {}
    for comp_idx, comp_name in enumerate(COMPONENTS):
        s = comp_idx * 4
        part = block[:, s : s + 4]
        scores[comp_name] = float(np.sqrt(np.mean(np.square(part))))
    likely = max(scores.items(), key=lambda kv: kv[1])[0]
    return likely, scores


# -----------------------------
# Label map helpers
# -----------------------------
def load_label_map_with_meta(label_map_path: str | None, class_ids: List[str]) -> Dict[str, Dict[str, str]]:
    base = {
        cid: {
            "label": cid,
            "description": f"Автоматически обнаруженная неисправность {cid}.",
            "recommendation": "Проверьте соответствующий узел и сравните с эталонной симуляцией.",
            "likely_component": "unknown",
        }
        for cid in class_ids
    }
    if not label_map_path or not os.path.exists(label_map_path):
        return base

    df = pd.read_csv(label_map_path)
    columns = {c.lower(): c for c in df.columns}
    id_col = columns.get("class_id") or columns.get("error_id") or columns.get("id")
    if not id_col:
        return base

    for _, row in df.iterrows():
        cid = str(row[id_col]).strip()
        if cid not in base:
            continue
        for src, dst in [
            ("label", "label"),
            ("description", "description"),
            ("recommendation", "recommendation"),
            ("likely_component", "likely_component"),
        ]:
            if src in columns and pd.notna(row[columns[src]]):
                base[cid][dst] = str(row[columns[src]]).strip()
    return base


# -----------------------------
# Window dataset
# -----------------------------
@dataclass
class WindowConfig:
    window_size: int = 128
    stride: int = 32


class PPMSignalWindowDataset(Dataset):
    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        if torch is None:
            raise RuntimeError("Для работы нужен torch")
        self.windows = torch.tensor(windows, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int):
        return self.windows[idx], self.labels[idx]


def split_into_windows(features: np.ndarray, cfg: WindowConfig) -> np.ndarray:
    t, c = features.shape
    if t < cfg.window_size:
        pad = np.zeros((cfg.window_size - t, c), dtype=np.float32)
        features = np.concatenate([features, pad], axis=0)
        t = features.shape[0]

    windows: List[np.ndarray] = []
    for start in range(0, t - cfg.window_size + 1, cfg.stride):
        w = features[start : start + cfg.window_size].T  # [C, W]
        windows.append(w.astype(np.float32))
    if not windows:
        windows.append(features[: cfg.window_size].T.astype(np.float32))
    return np.stack(windows, axis=0)


def build_training_windows(train_xlsx_path: str, label_map_path: str | None, cfg: WindowConfig):
    df, parse_report = clean_and_load_wide_table(train_xlsx_path)
    validate_block_layout(df)

    num_blocks = df.shape[1] // 16
    if num_blocks < 2:
        raise ValueError("Нужен файл с ideal-блоком и хотя бы одним блоком ошибки.")

    class_ids = [f"error_{i}" for i in range(1, num_blocks)]
    label_meta = load_label_map_with_meta(label_map_path, class_ids)
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}

    all_windows = []
    all_labels = []
    block_summary = []

    for block_idx in range(1, num_blocks):
        class_id = f"error_{block_idx}"
        block = get_block(df, block_idx)
        features = build_features_from_block(block)
        windows = split_into_windows(features, cfg)
        label_idx = class_to_idx[class_id]
        labels = np.full((windows.shape[0],), label_idx, dtype=np.int64)
        all_windows.append(windows)
        all_labels.append(labels)

        likely_comp, comp_scores = infer_likely_component_from_block(block)
        block_summary.append(
            {
                "class_id": class_id,
                "label": label_meta[class_id]["label"],
                "windows": int(windows.shape[0]),
                "likely_component_from_signal": likely_comp,
                **{f"score_{k}": float(v) for k, v in comp_scores.items()},
            }
        )

    X = np.concatenate(all_windows, axis=0)
    y = np.concatenate(all_labels, axis=0)
    return {
        "X": X,
        "y": y,
        "class_ids": class_ids,
        "class_to_idx": class_to_idx,
        "idx_to_class": {v: k for k, v in class_to_idx.items()},
        "label_meta": label_meta,
        "window_config": cfg,
        "parse_report": parse_report,
        "block_summary": block_summary,
        "input_channels": int(X.shape[1]),
    }


def build_prediction_windows(input_xlsx_path: str, cfg: WindowConfig) -> Dict[str, Any]:
    df, parse_report = clean_and_load_wide_table(input_xlsx_path)
    validate_block_layout(df)
    num_blocks = df.shape[1] // 16
    if num_blocks < 1:
        raise ValueError("Во входном файле должен быть хотя бы один блок из 16 столбцов.")

    blocks = []
    for i in range(num_blocks):
        block = get_block(df, i)
        feats = build_features_from_block(block)
        windows = split_into_windows(feats, cfg)
        likely_comp, comp_scores = infer_likely_component_from_block(block)
        blocks.append(
            {
                "block_index": i,
                "raw_block": block,
                "windows": windows,
                "likely_component": likely_comp,
                "component_scores": comp_scores,
            }
        )
    return {"blocks": blocks, "parse_report": parse_report, "num_blocks": num_blocks}


# -----------------------------
# CNN model
# -----------------------------
class PPMFaultCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.net(x)
        return self.head(x)


def save_json(obj: Dict[str, Any], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
