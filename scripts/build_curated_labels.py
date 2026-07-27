'''
Created on Thu Jun 11 2026
Updated on Tue Jun 16 2026
Updated on Wed Jun 17 2026
Updated on Mon Jul 27 2026

build the curated field-year labels

this is the hand-curated landmark version, not the full label definition

inputs:
data/processed/prelim_model/zeitgeist_vector.csv defines the years that can be modelled
data/curation/landmark_years.csv contains the manually curated anchor years

output:
data/processed/prelim_model/field_year_labels.csv

example:
python scripts/build_curated_labels.py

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
DEFAULT_LANDMARK_FILE  = CURATION_DATA_DIR / 'landmark_years.csv'
DEFAULT_OUTPUT_FILE    = PRELIM_MODEL_DIR / 'field_year_labels.csv'

PREDICTION_HORIZON_YEARS = 3

#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vector-file', type=Path, default=DEFAULT_VECTOR_FILE)
    parser.add_argument('--landmark-file', type=Path, default=DEFAULT_LANDMARK_FILE)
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


def read_landmarks(path: Path) -> dict[int, list[dict[str, str]]]:
    landmarks = defaultdict(list)
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            year = int(row['year'])
            landmarks[year].append(row)

    return landmarks


#%% labels
def build_label_rows(
        years: list[int],
        landmarks: dict[int, list[dict[str, str]]],
        ) -> list[dict[str, str | int]]:
    rows = []
    for year in years:
        year_landmarks = landmarks.get(year, [])
        future_landmarks = []
        years_to_next = ''
        for future_year in range(year + 1, year + PREDICTION_HORIZON_YEARS + 1):
            if landmarks.get(future_year):
                if years_to_next == '':
                    years_to_next = future_year - year
                future_landmarks.extend(landmarks[future_year])

        # for now these are anchor positives, not the whole training target
        rows.append({
            'year': year,
            'curated_breakthrough': int(bool(year_landmarks)),
            'curated_breakthrough_next_3y': int(bool(future_landmarks)),
            'years_to_next_curated_breakthrough': years_to_next,
            'curated_landmark_count': len(year_landmarks),
            'curated_landmark_keys': '; '.join(
                row['key']
                for row in year_landmarks
            ),
            'curated_landmark_titles': '; '.join(
                row['title']
                for row in year_landmarks
            ),
            'next_curated_landmark_keys': '; '.join(
                row['key']
                for row in future_landmarks
            ),
            'next_curated_landmark_titles': '; '.join(
                row['title']
                for row in future_landmarks
            ),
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
    landmarks = read_landmarks(args.landmark_file)
    rows = build_label_rows(years, landmarks)
    write_csv(rows, args.output_file)

    positive_years = [row['year'] for row in rows if row['curated_breakthrough']]
    leadup_years = [
        row['year'] for row in rows
        if row['curated_breakthrough_next_3y']
    ]
    landmark_count = sum(row['curated_landmark_count'] for row in rows)

    print('----- labels')
    print(f'wrote {args.output_file} ({len(rows)} years)')
    print(f'curated anchor years: {len(positive_years)}')
    print(f'curated lead-up years, next {PREDICTION_HORIZON_YEARS}y: {len(leadup_years)}')
    print(f'curated anchor papers: {landmark_count}')
    print('these anchors still need metric-derived candidates before I trust the model')


if __name__ == '__main__':
    main()
