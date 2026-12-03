"""EdNet-KT1: fixed sample of 4,702 students with >10 valid interactions.

Matches the IEKT paper's sample size and eligibility, not its unpublished IDs.
"""
import argparse
import csv
import gzip
import random
import shutil
from pathlib import Path


def valid_history(path, questions):
    rows = []
    with path.open(encoding='utf-8', newline='') as f:
        for index, row in enumerate(csv.DictReader(f)):
            q = row['question_id']
            if q not in questions or row['user_answer'] not in {'a', 'b', 'c', 'd'}:
                continue
            if not row['timestamp'].isdigit() or not row['elapsed_time'].isdigit():
                continue
            answer, tags = questions[q]
            rows.append((int(row['timestamp']), index, q, tags,
                         int(row['user_answer'] == answer), int(row['elapsed_time'])))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def load_questions(root):
    questions = {}
    with (root/'contents/questions.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            tags = row['tags'].split(';')
            if not tags or any(not t.isdigit() for t in tags) or row['correct_answer'] not in {'a','b','c','d'}:
                continue
            if len(tags) > 7:
                raise ValueError(f"Invalid concept tags: {row['question_id']}")
            if row['question_id'] in questions:
                raise ValueError('Duplicate question metadata')
            questions[row['question_id']] = row['correct_answer'], '_'.join(tags)
    return questions


def sample_students(root, destination, seed=42):
    root, destination = Path(root), Path(destination)
    questions = load_questions(root)
    paths = sorted((root/'KT1').glob('u*.csv'), key=lambda p: int(p.stem[1:]))
    random.Random(seed).shuffle(paths)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix+'.partial')
    students = interactions = examined = 0
    with partial.open('w', encoding='utf-8', newline='') as out:
        for path in paths:
            examined += 1
            rows = valid_history(path, questions)
            if len(rows) <= 10:
                continue
            out.write(f'{int(path.stem[1:])},{len(rows)}\n')
            for column in (2, 3, 4, 0, 5):
                out.write(','.join(str(row[column]) for row in rows)+'\n')
            students += 1
            interactions += len(rows)
            if students % 1000 == 0:
                print(f'Sampled {students} students', flush=True)
            if students == 4702:
                break
    if students != 4702:
        raise ValueError(f'Only {students} eligible students found')
    partial.replace(destination)
    print(f'Seed {seed}: {students} students, {interactions} interactions; examined {examined} files', flush=True)


def read_data_from_csv(read_file, write_file):
    """Unpack the distributed sample; do not choose new students."""
    partial = Path(str(write_file)+'.partial')
    with gzip.open(read_file, 'rb') as source, partial.open('wb') as target:
        shutil.copyfileobj(source, target)
    with partial.open(encoding='utf-8') as f:
        students = 0
        while True:
            header = f.readline()
            if not header:
                break
            _, n = header.strip().split(',')
            columns = [f.readline().strip().split(',') for _ in range(5)]
            if int(n) <= 10 or any(len(c) != int(n) for c in columns) or set(columns[2]) - {'0', '1'}:
                raise ValueError('Invalid fixed student history')
            students += 1
    if students != 4702:
        raise ValueError(f'Expected 4702 students, found {students}')
    partial.replace(write_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='EdNet directory with KT1/ and contents/')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    sample_students(args.source, args.output, args.seed)
