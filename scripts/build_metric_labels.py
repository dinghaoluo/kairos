'''
Created on Wed Jun 17 2026
Updated on Thu Jun 18 2026
Updated on Mon Jul 27 2026

build the metric-derived candidate table

inputs:
saved OpenAlex work pages under data/raw/works

output:
data/processed/prelim_model/metric_label_candidates.csv

example:
python scripts/build_metric_labels.py

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from kairos.data.config import MODEL_START_YEAR, PROCESSED_DATA_DIR, RAW_DATA_DIR
from kairos.data.work import work_is_excluded


#%% parameters
PRELIM_MODEL_DIR          = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_CANDIDATE_OUTPUT  = PRELIM_MODEL_DIR / 'metric_label_candidates.csv'

DATA_CUTOFF_YEAR = 2025

# provisional maturity window for retrospective citation ranking
LIFETIME_LABEL_LAG_YEARS = 5

TOP_SHARE = 0.01
MIN_CITED_BY_COUNT = 100

DEFAULT_LAYER = 'core_nn'


#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer', default=DEFAULT_LAYER)
    parser.add_argument('--start-year', type=int, default=MODEL_START_YEAR)
    parser.add_argument('--end-year', type=int, default=DATA_CUTOFF_YEAR)
    parser.add_argument('--candidate-output', type=Path, default=DEFAULT_CANDIDATE_OUTPUT)
    return parser.parse_args()


#%% raw pages
def work_year_dirs(layer: str, start_year: int, end_year: int) -> list[Path]:
    directories = []
    layer_dir = RAW_DATA_DIR / 'works' / layer
    for year_dir in sorted(layer_dir.glob('*')):
        if not year_dir.is_dir():
            continue
        year = int(year_dir.name)
        if start_year <= year <= end_year:
            directories.append(year_dir)
    return directories


def journal_name(work: dict[str, Any]) -> str:
    openalex_source = (work.get('primary_location') or {}).get('source') or {}
    return openalex_source.get('display_name') or ''


def authors(work: dict[str, Any]) -> str:
    names = []
    for authorship in work.get('authorships') or []:
        author = authorship.get('author') or {}
        names.append(author.get('display_name') or '')
    return '; '.join(name for name in names if name)


def collect_work_rows(layer: str, start_year: int, end_year: int) -> list[dict[str, Any]]:
    rows = []
    directories = work_year_dirs(layer, start_year, end_year)
    for directory in tqdm(directories, desc='raw years', unit='year'):
        for page_path in sorted(directory.glob('*.json')):
            payload = json.loads(page_path.read_text(encoding='utf-8'))
            for work in payload['results']:
                if work_is_excluded(work['id']):
                    continue

                publication_year = int(work['publication_year'])
                rows.append({
                    'openalex_id': work['id'],
                    'publication_year': publication_year,
                    'event_year': '',
                    'title': work.get('title') or work.get('display_name') or '',
                    'authors': authors(work),
                    'journal': journal_name(work),
                    'lifetime_citations': int(work.get('cited_by_count') or 0),
                    'same_year_rank': '',
                    'cohort_size': '',
                    'decision': '',
                    'notes': '',
                })
    return rows


#%% labels
def top_cutoff(values: list[int]) -> int:
    values = sorted(values)
    top_count = math.ceil(len(values) * TOP_SHARE)
    return values[-top_count]


def metric_candidate_rows(rows: list[dict[str, Any]], end_year: int) -> list[dict[str, Any]]:
    last_mature_year = end_year - LIFETIME_LABEL_LAG_YEARS
    by_year = defaultdict(list)
    for row in rows:
        if row['publication_year'] <= last_mature_year:
            by_year[row['publication_year']].append(row)

    candidates = []
    for _, bucket in sorted(by_year.items()):
        bucket = sorted(bucket, key=lambda row: row['lifetime_citations'], reverse=True)
        # same-year cohorts are the least silly way to use lifetime citations here
        threshold = max(
            MIN_CITED_BY_COUNT,
            top_cutoff([row['lifetime_citations'] for row in bucket]),
        )
        for rank, row in enumerate(bucket, start=1):
            row['cohort_size'] = len(bucket)
            row['same_year_rank'] = rank
            if row['lifetime_citations'] >= threshold:
                candidates.append(row)
    return candidates


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


#%% main
def main() -> None:
    args = parse_args()
    mature_end_year = args.end_year - LIFETIME_LABEL_LAG_YEARS
    rows = collect_work_rows(args.layer, args.start_year, mature_end_year)
    candidates = metric_candidate_rows(rows, args.end_year)

    write_csv(candidates, args.candidate_output)

    print('----- metric-label candidates')
    print(f'wrote {args.candidate_output} ({len(candidates)} candidate works)')
    print('metric labels rank lifetime citations only within the same publication year')
    print(f'recent years after {args.end_year - LIFETIME_LABEL_LAG_YEARS} are left unlabelled')


if __name__ == '__main__':
    main()
