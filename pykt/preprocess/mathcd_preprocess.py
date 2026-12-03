"""Convert one MathCD subset to pyKT's six-line student sequence format.

Use raw chronological histories and canonical Q-matrix IDs, not the supplied
cognitive-diagnosis interaction split. Text is intentionally not consumed.
"""
import csv
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from .utils import write_txt

RAW_FILES = {"Grade3": "grade_3_data_en.csv", "Math50k": "grade_4_5_data.csv",
             "MidMath": "grade_7_data.csv"}


def read_data_from_csv(read_file, write_file):
    """read_file is the extracted subset directory containing raw/ and mapping/."""
    root = Path(read_file)
    with (root / "mapping/id_mapping.json").open(encoding="utf-8-sig") as f:
        mapping = json.load(f)
    for key in ("students", "exercises", "kcs"):
        values = list(mapping[key].values())
        if any(type(v) is not int for v in values) or sorted(values) != list(range(len(values))):
            raise ValueError(f"{key}: expected unique contiguous integer IDs")
    exercise_ids = set(mapping["exercises"].values())
    q2c = {}
    with (root / "mapping/q_matrix.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            q, cs = int(row["exercise_id"]), json.loads(row["kc_ids"])
            if q in q2c or q not in exercise_ids:
                raise ValueError(f"Invalid or duplicate exercise in Q matrix: {q}")
            if not cs or any(type(c) is not int or not 0 <= c < len(mapping["kcs"]) for c in cs) or len(set(cs)) != len(cs):
                raise ValueError(f"Invalid knowledge concepts for exercise {q}")
            q2c[q] = "_".join(map(str, cs))
    raw = root / "raw" / RAW_FILES[root.name]
    histories = defaultdict(list)
    pairs = set()
    with raw.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"student_id", "exercise_id", "correct", "timestamp", "interaction_order"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing raw fields: {required - set(reader.fieldnames or [])}")
        for row in reader:
            uid = mapping["students"][row["student_id"]]
            qid = mapping["exercises"][row["exercise_id"]]
            label = float(row["correct"])
            if label not in (0, 1):
                raise ValueError(f"Non-binary correctness: {row['correct']}")
            if (uid, qid) in pairs:
                raise ValueError(f"Duplicate student-exercise pair: {uid}, {qid}")
            pairs.add((uid, qid))
            timestamp = datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S")
            # Source timezone is unspecified: encode naive milliseconds without
            # interpreting it as the machine's local timezone or shifting it.
            milliseconds = (timestamp - datetime(1970, 1, 1)) // timedelta(milliseconds=1)
            histories[uid].append((int(row["interaction_order"]), qid, q2c[qid], int(label), milliseconds))
    sequences = []
    for uid, rows in sorted(histories.items()):
        rows.sort()
        if [r[0] for r in rows] != list(range(len(rows))):
            raise ValueError(f"Student {uid}: missing or duplicate interaction order")
        if [r[4] for r in rows] != sorted(r[4] for r in rows):
            raise ValueError(f"Student {uid}: order contradicts timestamps")
        sequences.append([[str(uid), str(len(rows))]] +
                         [[str(r[i]) for r in rows] for i in (1, 2, 3, 4)] + [["NA"]])
    if not sequences:
        raise ValueError("No interactions found")
    write_txt(write_file, sequences)
    print(f"MathCD {root.name}: {len(pairs)} interactions, {len(histories)} students; no raw interactions dropped")
