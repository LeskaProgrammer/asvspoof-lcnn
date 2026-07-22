import csv
from pathlib import Path

import numpy as np

from calculate_eer import compute_eer

PROTOCOL_NAME = "ASVspoof2019.LA.cm.eval.trl.txt"
SOLUTIONS_DIR = "students_solutions"


def read_protocol_labels(protocol_path):
    labels = {}
    with protocol_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            fields = line.strip().split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(
                    f"{protocol_path}:{line_number} has {len(fields)} fields, expected 5"
                )
            _, utt_id, _, _, label_name = fields
            if label_name == "spoof":
                labels[utt_id] = 0
            elif label_name == "bonafide":
                labels[utt_id] = 1
            else:
                raise ValueError(f"Unknown label '{label_name}' for {utt_id}")
    if not labels:
        raise ValueError(f"No labels found in {protocol_path}")
    return labels


def read_solution_csv(csv_path):
    utt_ids = []
    scores = []
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        for row_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise ValueError(
                    f"{csv_path}:{row_number} has {len(row)} columns, expected 2"
                )
            utt_id, score = row
            try:
                score = float(score)
            except ValueError as error:
                raise ValueError(
                    f"{csv_path}:{row_number} score is not a float: {score}"
                ) from error
            utt_ids.append(utt_id)
            scores.append(score)
    if not utt_ids:
        raise ValueError(f"{csv_path} is empty")
    if len(set(utt_ids)) != len(utt_ids):
        raise ValueError(f"{csv_path} contains duplicated utterance IDs")
    if not np.isfinite(np.asarray(scores, dtype=np.float64)).all():
        raise ValueError(f"{csv_path} contains NaN or Inf scores")
    return utt_ids, scores


def evaluate_solution(csv_path, labels_by_utt_id):
    utt_ids, scores = read_solution_csv(csv_path)
    utt_id_set = set(utt_ids)
    missing = [utt_id for utt_id in labels_by_utt_id if utt_id not in utt_id_set]
    extra = [utt_id for utt_id in utt_ids if utt_id not in labels_by_utt_id]
    if missing:
        raise ValueError(f"{csv_path} misses {len(missing)} utterance IDs")
    if extra:
        raise ValueError(f"{csv_path} has {len(extra)} unknown utterance IDs")

    ordered_scores = []
    ordered_labels = []
    scores_by_utt_id = dict(zip(utt_ids, scores))
    for utt_id, label in labels_by_utt_id.items():
        ordered_scores.append(scores_by_utt_id[utt_id])
        ordered_labels.append(label)

    scores = np.asarray(ordered_scores, dtype=np.float64)
    labels = np.asarray(ordered_labels, dtype=np.int64)
    eer, threshold = compute_eer(scores[labels == 1], scores[labels == 0])
    return {
        "eer": float(eer * 100.0),
        "threshold": float(threshold),
    }


def main():
    root = Path(__file__).resolve().parent
    protocol_path = root / PROTOCOL_NAME
    solutions_dir = root / SOLUTIONS_DIR

    if not protocol_path.exists():
        raise FileNotFoundError(f"Protocol file is missing: {protocol_path}")
    if not solutions_dir.exists():
        raise FileNotFoundError(f"Solutions directory is missing: {solutions_dir}")

    labels_by_utt_id = read_protocol_labels(protocol_path)
    csv_files = sorted(solutions_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {solutions_dir}")

    for csv_path in csv_files:
        result = evaluate_solution(csv_path, labels_by_utt_id)
        print(
            f"{csv_path.name}: EER={result['eer']:.6f}, "
            f"threshold={result['threshold']:.6f}"
        )


if __name__ == "__main__":
    main()
