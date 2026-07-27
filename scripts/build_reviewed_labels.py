'''
Created on Wed Jun 17 2026
Updated on Thu Jun 18 2026
Updated on Mon Jul 27 2026

build the reviewed field-year labels

updated because the metric-label tail cannot be treated as quiet negative years, and because the review table now uses columns I would actually inspect

inputs:
data/processed/prelim_model/zeitgeist_vector.csv defines the model years
data/curation/landmark_years.csv gives the curated anchor papers
data/curation/metric_label_candidate_review.csv gives the reviewed metric-positive papers

output:
data/processed/prelim_model/field_year_reviewed_labels.csv

example:
python scripts/build_reviewed_labels.py

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from kairos.data.config import (
    CURATION_DATA_DIR,
    END_YEAR,
    MODEL_START_YEAR,
    PROCESSED_DATA_DIR,
)


#%% parameters
PRELIM_MODEL_DIR       = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_VECTOR_FILE    = PRELIM_MODEL_DIR / 'zeitgeist_vector.csv'
DEFAULT_CURATED_FILE   = CURATION_DATA_DIR / 'landmark_years.csv'
DEFAULT_METRIC_FILE    = CURATION_DATA_DIR / 'metric_label_candidate_review.csv'
DEFAULT_OUTPUT_FILE    = PRELIM_MODEL_DIR / 'field_year_reviewed_labels.csv'

PREDICTION_HORIZON_YEARS = 3

# citation-ranked candidates mature through 2020; three-year targets through 2017
METRIC_LABELS_OBSERVED_THROUGH_YEAR = 2020


#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vector-file', type=Path, default=DEFAULT_VECTOR_FILE)
    parser.add_argument('--curated-file', type=Path, default=DEFAULT_CURATED_FILE)
    parser.add_argument('--metric-file', type=Path, default=DEFAULT_METRIC_FILE)
    parser.add_argument('--output-file', type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument('--start-year', type=int, default=MODEL_START_YEAR)
    parser.add_argument('--end-year', type=int, default=END_YEAR)
    return parser.parse_args()


#%% readers
def vector_years(path: Path, start_year: int, end_year: int) -> list[int]:
    years = []
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            year = int(row['year'])
            if start_year <= year <= end_year:
                years.append(year)

    return sorted(set(years))


def add_work(
        works_by_year,
        year: int,
        openalex_id: str,
        title: str,
        label_type: str,
        ) -> None:
    if openalex_id in works_by_year[year]:
        works_by_year[year][openalex_id]['label_types'].add(label_type)
    else:
        works_by_year[year][openalex_id] = {
            'openalex_id': openalex_id,
            'title': title,
            'label_types': {label_type},
        }


def read_label_works(curated_file: Path, metric_file: Path):
    works_by_year = defaultdict(dict)

    with curated_file.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            add_work(
                works_by_year,
                int(row['year']),
                row['openalex_id'],
                row['title'],
                'curated',
            )

    with metric_file.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            # checked decision and event year override the raw metric pass
            if row['decision'] != 'keep':
                continue
            year = int(row['event_year'])
            add_work(
                works_by_year,
                year,
                row['openalex_id'],
                row['title'],
                'metric',
            )

    return works_by_year


def build_label_rows(
        years: list[int],
        works_by_year,
        observed_through_year: int,
        ) -> list[dict[str, str | int]]:
    rows = []
    for year in years:
        works = list(works_by_year.get(year, {}).values())
        future_works = []
        years_to_next = ''
        label_observed = int(year <= observed_through_year)
        next_3y_observed = int(year + PREDICTION_HORIZON_YEARS <= observed_through_year)

        for future_year in range(year + 1, year + PREDICTION_HORIZON_YEARS + 1):
            next_works = list(works_by_year.get(future_year, {}).values())
            if next_works and years_to_next == '':
                years_to_next = future_year - year
            future_works.extend(next_works)

        rows.append({
            'year': year,
            'reviewed_label_observed': label_observed,
            'reviewed_next_3y_observed': next_3y_observed,
            'reviewed_breakthrough': int(bool(works)) if label_observed else '',
            'reviewed_breakthrough_next_3y': int(bool(future_works)) if next_3y_observed else '',
            'years_to_next_reviewed_breakthrough': years_to_next if next_3y_observed else '',
            'reviewed_work_count': len(works) if label_observed else '',
            'reviewed_curated_count': sum('curated' in work['label_types'] for work in works),
            'reviewed_metric_count': sum('metric' in work['label_types'] for work in works),
            'reviewed_openalex_ids': '; '.join(str(work['openalex_id']) for work in works),
            'reviewed_titles': '; '.join(str(work['title']) for work in works),
            'next_reviewed_openalex_ids': '; '.join(str(work['openalex_id']) for work in future_works),
            'next_reviewed_titles': '; '.join(str(work['title']) for work in future_works),
        })

    return rows


def write_csv(rows: list[dict[str, str | int]], path: Path) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


#%% main
def main() -> None:
    args = parse_args()
    years = vector_years(args.vector_file, args.start_year, args.end_year)
    works_by_year = read_label_works(args.curated_file, args.metric_file)
    observed_through_year = METRIC_LABELS_OBSERVED_THROUGH_YEAR
    rows = build_label_rows(years, works_by_year, observed_through_year)
    write_csv(rows, args.output_file)

    positive_years = [row['year'] for row in rows if row['reviewed_breakthrough'] == 1]
    leadup_years = [row['year'] for row in rows if row['reviewed_breakthrough_next_3y'] == 1]
    work_count = sum(int(row['reviewed_work_count'] or 0) for row in rows)
    curated_count = sum(row['reviewed_curated_count'] for row in rows)
    metric_count = sum(row['reviewed_metric_count'] for row in rows)

    print('----- reviewed labels')
    print(f'wrote {args.output_file} ({len(rows)} years)')
    print(f'reviewed labels observed through {observed_through_year}')
    print(f'reviewed positive years: {len(positive_years)}')
    print(f'reviewed lead-up years, next {PREDICTION_HORIZON_YEARS}y: {len(leadup_years)}')
    print(f'reviewed works: {work_count}')
    print(f'curated anchor links: {curated_count}')
    print(f'metric candidate links: {metric_count}')


if __name__ == '__main__':
    main()
