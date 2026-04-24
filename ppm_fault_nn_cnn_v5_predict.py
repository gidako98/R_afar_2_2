from __future__ import annotations

import argparse
import json

import pandas as pd
import torch

from ppm_fault_nn_cnn_v5_common import (
    PPMFaultCNN,
    WindowConfig,
    build_prediction_windows,
    save_json,
)


def format_diag(diag: dict) -> str:
    top = diag["top_candidates"]
    top_text = ", ".join(
        f"{x['label']} ({100.0 * x['probability']:.1f}%)" for x in top[:3]
    )
    return (
        f"Предполагаемая неисправность: {diag['label']} ({diag['class_id']}).\n"
        f"Наиболее вероятно неисправен узел: {diag['likely_component']}.\n"
        f"Уверенность модели: {100.0 * diag['confidence']:.1f}%.\n"
        f"Описание: {diag['description']}\n"
        f"Рекомендация: {diag['recommendation']}\n"
        f"Ближайшие варианты по мнению сети: {top_text}."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-xlsx", required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--pred-json-out", default="prediction_nn_v5.json")
    ap.add_argument("--pred-csv-out", default="prediction_nn_v5.csv")
    args = ap.parse_args()

    payload = torch.load(args.model_path, map_location="cpu")
    cfg = WindowConfig(**payload["window_config"])
    pred_bundle = build_prediction_windows(args.input_xlsx, cfg)

    model = PPMFaultCNN(payload["in_channels"], payload["num_classes"])
    model.load_state_dict(payload["model_state"])
    model.eval()

    diagnoses = []
    for block_info in pred_bundle["blocks"]:
        windows = torch.tensor(block_info["windows"], dtype=torch.float32)
        with torch.no_grad():
            logits = model(windows)
            probs = torch.softmax(logits, dim=1).mean(dim=0)
            probs_np = probs.numpy()

        best_idx = int(probs.argmax().item())
        class_id = payload["class_ids"][best_idx]
        meta = payload["label_meta"].get(class_id, {})

        ranked_idx = list(reversed(probs_np.argsort().tolist()))
        top_candidates = []
        for idx in ranked_idx[:5]:
            cid = payload["class_ids"][idx]
            m = payload["label_meta"].get(cid, {})
            top_candidates.append(
                {
                    "class_id": cid,
                    "label": m.get("label", cid),
                    "probability": float(probs_np[idx]),
                }
            )

        diag = {
            "block_index": int(block_info["block_index"]),
            "class_id": class_id,
            "label": meta.get("label", class_id),
            "confidence": float(probs_np[best_idx]),
            "description": meta.get("description", ""),
            "recommendation": meta.get("recommendation", ""),
            "likely_component": meta.get("likely_component") or block_info["likely_component"],
            "signal_likely_component": block_info["likely_component"],
            "top_candidates": top_candidates,
        }
        diag["human_readable"] = format_diag(diag)
        diagnoses.append(diag)

    result = {
        "input_file": args.input_xlsx,
        "parse_report": pred_bundle["parse_report"],
        "num_blocks": pred_bundle["num_blocks"],
        "diagnoses": diagnoses,
    }
    save_json(result, args.pred_json_out)

    flat_rows = []
    for d in diagnoses:
        row = {
            "block_index": d["block_index"],
            "class_id": d["class_id"],
            "label": d["label"],
            "confidence": d["confidence"],
            "likely_component": d["likely_component"],
            "signal_likely_component": d["signal_likely_component"],
            "description": d["description"],
            "recommendation": d["recommendation"],
            "human_readable": d["human_readable"],
        }
        for i, item in enumerate(d["top_candidates"], start=1):
            row[f"top{i}_class_id"] = item["class_id"]
            row[f"top{i}_label"] = item["label"]
            row[f"top{i}_probability"] = item["probability"]
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(args.pred_csv_out, index=False, encoding="utf-8-sig")

    for d in diagnoses:
        print(d["human_readable"])
        print()
    print(f"JSON сохранён: {args.pred_json_out}")
    print(f"CSV сохранён: {args.pred_csv_out}")


if __name__ == "__main__":
    main()
