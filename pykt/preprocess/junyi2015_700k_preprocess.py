"""Whole-student sample of the project's Junyi2015_7k student sample.

Preserves every selected student's complete history and original order.
This dataset is neither full Junyi2015 nor the IEKT authors' Junyi sample.
"""
import argparse
import gzip
import random
import shutil
from pathlib import Path


def iter_students(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as source:
        while True:
            first = source.readline()
            if not first:
                break
            lines = [first] + [source.readline() for _ in range(5)]
            if not all(lines):
                raise ValueError('Truncated six-line student record')
            uid, length = first.strip().split(',')
            length = int(length)
            columns = [line.strip().split(',') for line in lines[1:]]
            if length < 1 or any(c != ['NA'] and len(c) != length for c in columns):
                raise ValueError(f'Student {uid}: inconsistent sequence lengths')
            if set(columns[2]) - {'0', '1'}:
                raise ValueError(f'Student {uid}: non-binary responses')
            yield uid, length, columns


def sample_students(source, destination, count=700000, seed=42):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError('Source and destination must differ')
    population = [(uid, n) for uid, n, _ in iter_students(source) if n > 10]
    if len({uid for uid, _ in population}) != len(population):
        raise ValueError('Duplicate student IDs')
    population.sort()
    random.Random(seed).shuffle(population)
    cumulative = 0
    best_error = abs(count)
    best_size = 0
    for size, (_, length) in enumerate(population, 1):
        cumulative += length
        error = abs(cumulative-count)
        if error < best_error:
            best_error, best_size = error, size
        if cumulative >= count:
            break
    selected = {uid for uid, _ in population[:best_size]}
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.partial')
    offset = students = written = 0
    with partial.open('w', encoding='utf-8', newline='') as out:
        for uid, length, columns in iter_students(source):
            indices = list(range(length)) if uid in selected else []
            offset += length
            if not indices:
                continue
            students += 1
            written += len(indices)
            out.write(f'{uid},{len(indices)}\n')
            for column in columns:
                out.write('NA\n' if column == ['NA'] else ','.join(column[i] for i in indices)+'\n')
    partial.replace(destination)
    print(f'Seed {seed}: {written} interactions (target {count}), {students} complete students', flush=True)


def read_data_from_csv(read_file, write_file):
    """Materialize the distributed fixed sample; do not resample or split it."""
    destination = Path(write_file)
    partial = destination.with_suffix(destination.suffix+'.partial')
    with gzip.open(read_file, 'rb') as source, partial.open('wb') as target:
        shutil.copyfileobj(source, target)
    count = sum(n for _, n, _ in iter_students(partial))
    partial.replace(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--count', type=int, default=700000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    sample_students(args.source, args.output, args.count, args.seed)
