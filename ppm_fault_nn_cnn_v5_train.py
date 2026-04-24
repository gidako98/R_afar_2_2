from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from ppm_fault_nn_cnn_v5_common import (
    PPMSignalWindowDataset,
    PPMFaultCNN,
    WindowConfig,
    build_training_windows,
    save_json,
)


def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    probs_all = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1).cpu().numpy()
            y_pred.extend(pred.tolist())
            y_true.extend(yb.numpy().tolist())
            probs_all.append(probs.cpu().numpy())
    probs_all = np.concatenate(probs_all, axis=0) if probs_all else np.zeros((0, 0))
    acc = float((np.asarray(y_true) == np.asarray(y_pred)).mean()) if y_true else 0.0
    return acc, y_true, y_pred, probs_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-xlsx", required=True)
    ap.add_argument("--model-out", required=True)
    ap.add_argument("--label-map", default=None)
    ap.add_argument("--report-out", default="train_report_nn_v5.json")
    ap.add_argument("--window-size", type=int, default=128)
    ap.add_argument("--stride", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    cfg = WindowConfig(window_size=args.window_size, stride=args.stride)
    bundle = build_training_windows(args.train_xlsx, args.label_map, cfg)
    X, y = bundle["X"], bundle["y"]

    idx = np.arange(len(y))
    train_idx, val_idx = train_test_split(
        idx, test_size=0.2, random_state=42, stratify=y
    )
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    train_ds = PPMSignalWindowDataset(X_train, y_train)
    val_ds = PPMSignalWindowDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PPMFaultCNN(bundle["input_channels"], len(bundle["class_ids"])).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optim.step()
            running_loss += float(loss.item()) * xb.size(0)

        train_loss = running_loss / max(len(train_ds), 1)
        val_acc, _, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_acc, y_true, y_pred, _ = evaluate(model, val_loader, device)
    target_names = [bundle["label_meta"][cid]["label"] for cid in bundle["class_ids"]]
    report_text = classification_report(
        y_true,
        y_pred,
        target_names=target_names,
        zero_division=0,
    )

    model_payload = {
        "model_state": model.state_dict(),
        "in_channels": bundle["input_channels"],
        "num_classes": len(bundle["class_ids"]),
        "class_ids": bundle["class_ids"],
        "label_meta": bundle["label_meta"],
        "window_config": {
            "window_size": cfg.window_size,
            "stride": cfg.stride,
        },
        "parse_report": bundle["parse_report"],
        "block_summary": bundle["block_summary"],
        "history": history,
    }
    torch.save(model_payload, args.model_out)

    report = {
        "validation_accuracy": float(val_acc),
        "num_train_samples": int(len(train_ds)),
        "num_val_samples": int(len(val_ds)),
        "num_classes": int(len(bundle["class_ids"])),
        "classification_report": report_text,
        "history": history,
    }
    save_json(report, args.report_out)

    print(f"Модель сохранена: {args.model_out}")
    print(json.dumps({k: v for k, v in report.items() if k != 'classification_report' and k != 'history'}, ensure_ascii=False, indent=2))
    print(report_text)
    print(f"Отчёт сохранён: {args.report_out}")


if __name__ == "__main__":
    main()
