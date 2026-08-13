"""
Scores trained models against the held-out dataset/benchmark/ set and
appends the results to evaluation_results/benchmark_results.json.

Unlike evaluate.py (which scores against dataset/val, a split the model's
checkpoint selection already saw), this scores against a fixed, manually
verified set that training never touches — so results are comparable
across runs and reflect real-world accuracy, not just val-split agreement.

Run from the backend/ directory:
    python training/benchmark.py --clahe
"""

import torch
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import json
import os
import argparse
from datetime import datetime
from clahe_transform import CLAHETransform
from evaluate import build_model, ARCHS

BENCHMARK_DIR = 'dataset/benchmark'
CLASS_NAMES_PATH = 'models/class_names.txt'
EVAL_OUTPUT_DIR = 'evaluation_results'
RESULTS_LOG = os.path.join(EVAL_OUTPUT_DIR, 'benchmark_results.json')


def evaluate_on_benchmark(model_name, model_path, class_names, use_clahe, device):
    clahe_step = [CLAHETransform()] if use_clahe else []
    transform = transforms.Compose(clahe_step + [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(BENCHMARK_DIR, transform)
    if dataset.classes != class_names:
        raise ValueError(
            f"{BENCHMARK_DIR} classes {dataset.classes} don't match "
            f"{CLASS_NAMES_PATH} {class_names}"
        )
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)

    model = build_model(model_name, len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    accuracy = float(np.mean(all_preds == all_labels))
    report = classification_report(
        all_labels, all_preds, target_names=class_names,
        output_dict=True, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=range(len(class_names)))

    per_class = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall": round(report[cls]["recall"], 4),
            "f1_score": round(report[cls]["f1-score"], 4),
            "support": int(report[cls]["support"]),
        }
        for cls in class_names
    }

    # dataset uses shuffle=False so index order matches dataset.samples
    image_paths = [s[0] for s in dataset.samples]
    misclassified = []
    for i in range(len(all_preds)):
        if all_preds[i] != all_labels[i]:
            misclassified.append({
                "file":            os.path.basename(image_paths[i]),
                "true_label":      class_names[all_labels[i]],
                "predicted_label": class_names[all_preds[i]],
                "confidence":      round(float(all_probs[i][all_preds[i]]), 4),
            })

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": class_names, "matrix": cm.tolist()},
        "total_samples": len(all_labels),
        "misclassified": misclassified,
    }


def main():
    parser = argparse.ArgumentParser(description="Score trained models against dataset/benchmark.")
    parser.add_argument('--model', choices=ARCHS + ['all'], default='all')
    parser.add_argument('--clahe', action='store_true',
                         help='Evaluate the CLAHE-trained models (models/*_clahe.pth) with matching CLAHE preprocessing. '
                              'Without this flag, evaluates the non-CLAHE comparison models in archive/.')
    args = parser.parse_args()

    if not os.path.exists(BENCHMARK_DIR):
        print(f"Error: {BENCHMARK_DIR} not found. Populate it with verified images first.")
        return

    with open(CLASS_NAMES_PATH) as f:
        class_names = [line.strip() for line in f if line.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    suffix = '_clahe' if args.clahe else ''
    # Same convention as train.py/evaluate.py: CLAHE (production) weights live in
    # models/, non-CLAHE (comparison-only) weights live in archive/.
    base_dir = 'models' if args.clahe else 'archive'
    models_to_run = ARCHS if args.model == 'all' else [args.model]

    os.makedirs(EVAL_OUTPUT_DIR, exist_ok=True)
    log = []
    if os.path.exists(RESULTS_LOG):
        with open(RESULTS_LOG) as f:
            log = json.load(f)

    for model_name in models_to_run:
        model_path = os.path.join(base_dir, f'{model_name}{suffix}.pth')
        if not os.path.exists(model_path):
            print(f"Skipping {model_name} — {model_path} not found.")
            continue

        print(f"\nBenchmarking {model_name.upper()}{' + CLAHE' if args.clahe else ''} ...")
        result = evaluate_on_benchmark(model_name, model_path, class_names, args.clahe, device)
        entry = {
            "timestamp": datetime.now().isoformat(timespec='seconds'),
            "model": model_name,
            "clahe": args.clahe,
            **result,
        }
        log.append(entry)

        print(f"  Accuracy: {result['accuracy']*100:.2f}%   Macro F1: {result['macro_f1']}   (n={result['total_samples']})")
        for cls, m in result['per_class'].items():
            print(f"    {cls:10s} precision={m['precision']:.2f} recall={m['recall']:.2f} "
                  f"f1={m['f1_score']:.2f} (n={m['support']})")
        if result['misclassified']:
            print(f"  Misclassified ({len(result['misclassified'])}):")
            for m in result['misclassified']:
                print(f"    {m['file']}: true={m['true_label']} pred={m['predicted_label']} conf={m['confidence']}")

    with open(RESULTS_LOG, 'w') as f:
        json.dump(log, f, indent=2)
    print(f"\nResults appended to {RESULTS_LOG}")


if __name__ == '__main__':
    main()
