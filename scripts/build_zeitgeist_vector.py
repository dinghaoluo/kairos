'''
Created on Wed Jun 10 2026
Updated on Tue Jun 16 2026

build the preliminary field-year vector

inputs:
saved OpenAlex work/count pages under data/raw
data/curation/external_signal_windows.csv for hand-curated outside-context flags
data/processed/inventory_works.csv for abstract coverage counts

outputs:
data/processed/prelim_model/layer_year_features.csv
data/processed/prelim_model/zeitgeist_vector.csv

examples:
python scripts/build_zeitgeist_vector.py
python scripts/build_zeitgeist_vector.py --start-year 1955 --end-year 2025

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from tqdm import tqdm

from kairos.data.config import (
    BOUNDARY_LAYERS,
    CURATION_DATA_DIR,
    END_YEAR,
    MODEL_START_YEAR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    START_YEAR,
    BoundaryLayer,
)
from kairos.data.work import work_is_excluded


#%% parameters
PRELIM_MODEL_DIR       = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_LAYER_OUTPUT   = PRELIM_MODEL_DIR / 'layer_year_features.csv'
DEFAULT_VECTOR_OUTPUT  = PRELIM_MODEL_DIR / 'zeitgeist_vector.csv'
DEFAULT_EXTERNAL_FILE  = CURATION_DATA_DIR  / 'external_signal_windows.csv'

MODEL_FEATURE_COLUMNS = (
    'core_nn_publication_count_prior3_mean',
    'core_nn_log_publication_growth_prior3_mean',
    'core_nn_prior_layer_reference_share_prior3_mean',
    'core_nn_new_author_share_prior3_mean',
    'core_nn_topic_entropy_prior3_mean',
    'adjacent_ml_publication_count_prior3_mean',
    'cuda_programming_available_lag1',
    'imagenet_dataset_available_lag1',
)


#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--history-start-year', type=int, default=START_YEAR)
    parser.add_argument('--start-year', type=int, default=MODEL_START_YEAR)
    parser.add_argument('--end-year', type=int, default=END_YEAR)
    parser.add_argument('--layer-output', type=Path, default=DEFAULT_LAYER_OUTPUT)
    parser.add_argument('--vector-output', type=Path, default=DEFAULT_VECTOR_OUTPUT)
    parser.add_argument('--external-file', type=Path, default=DEFAULT_EXTERNAL_FILE)
    return parser.parse_args()


#%% small maths
def divide_or_blank(numerator: float, denominator: float) -> float | str:
    if denominator == 0:
        return ''
    return numerator / denominator


def log_growth(count: int, previous_count: int | None) -> float | str:
    if previous_count is None:
        return ''

    # raw ratios get weird in sparse early years; log makes growth and shrinkage less lopsided
    return math.log((count + 1) / (previous_count + 1))


def entropy(values: list[str]) -> float | str:
    if not values:
        return ''

    total = len(values)
    counts = Counter(values)
    return -sum(
        (count / total) * math.log(count / total)
        for count in counts.values()
    )


def jaccard_turnover(current: set[str], previous: set[str] | None) -> float | str:
    if previous is None:
        return ''
    if not current and not previous:
        return 0
    # jaccard turnover is 0 if the topic set is unchanged, 1 if nothing overlaps
    return 1 - (len(current & previous) / len(current | previous))


def number_or_blank(value: Any) -> float | str:
    if value == '' or value is None:
        return ''

    try:
        return float(value)
    except:
        return ''


#%% ids
def short_id(openalex_id: str | None) -> str:
    if not openalex_id:
        return ''
    return openalex_id.rsplit('/', 1)[-1]


#%% saved data readers
def read_work_records(layer: BoundaryLayer, year: int) -> list[dict[str, Any]]:
    records = []
    directory = RAW_DATA_DIR / 'works' / layer.key / str(year)
    pages = sorted(directory.glob('*.json'))
    if not pages:
        raise FileNotFoundError(f'no saved work pages for {layer.key} {year}')

    for page in pages:
        text = page.read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'empty JSON page: {page}')
        payload = json.loads(text)
        for work in payload.get('results') or []:
            if not work_is_excluded(work.get('id')):
                records.append(work)

    return records


def count_abstracts(
        layer: BoundaryLayer,
        year: int,
        abstract_counts: dict[tuple[str, int], tuple[int, int]],
        ) -> tuple[int, int]:
    if (layer.key, year) in abstract_counts:
        return abstract_counts[(layer.key, year)]

    records = 0
    abstracts = 0
    directory = RAW_DATA_DIR / 'abstracts' / layer.key / str(year)
    pages = sorted(directory.glob('*.json'))
    if not pages:
        raise FileNotFoundError(f'no saved abstract pages for {layer.key} {year}')

    for page in pages:
        text = page.read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'empty JSON page: {page}')
        payload = json.loads(text)
        results = payload.get('results') or []
        records += len(results)

        metadata_count = payload.get('metadata', {}).get('abstracts_seen')
        if isinstance(metadata_count, int):
            abstracts += metadata_count
        else:
            abstracts += sum(bool(work.get('abstract_inverted_index')) for work in results)

    return records, abstracts


def read_count(layer: BoundaryLayer, year: int) -> int:
    path = RAW_DATA_DIR / 'counts' / layer.key / f'{year}.json'
    text = path.read_text(encoding='utf-8')
    if not text.strip():
        raise ValueError(f'empty JSON page: {path}')
    payload = json.loads(text)
    return payload.get('works_count') or 0


def read_abstract_counts(path: Path) -> dict[tuple[str, int], tuple[int, int]]:
    counts = {}
    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            layer = row.get('layer') or ''
            year = int(row.get('year') or 0)
            records = int(row.get('abstract_records') or 0)
            abstracts = int(row.get('abstracts_seen') or 0)

            counts[(layer, year)] = (records, abstracts)

    return counts


#%% old count-only sketch, not used
# this was the first tempting version: read the inventory, count papers, call that a vector
# it checks years/layers, but it is mostly field size rather than 'ripeness'
# keep it here as a reminder of the wrong easy version
#
# counts = {}
# with (PROCESSED_DATA_DIR / 'inventory_works.csv').open(newline='', encoding='utf-8') as file:
#     for row in csv.DictReader(file):
#         layer = row.get('layer') or ''
#         year = int(row.get('year') or 0)
#         count = int(row.get('work_records') or row.get('count_works') or 0)
#         counts[(layer, year)] = count
#
# rows = []
# for year in range(MODEL_START_YEAR, END_YEAR + 1):
#     rows.append({
#         'year': year,
#         'core_nn_publication_count': counts.get(('core_nn', year), 0),
#         'adjacent_ml_publication_count': counts.get(('adjacent_ml', year), 0),
#         'broad_cs_publication_count': counts.get(('broad_cs', year), 0),
#     })


#%% work-layer features
def work_layer_row(
        layer: BoundaryLayer,
        year: int,
        works: list[dict[str, Any]],
        abstract_counts: dict[tuple[str, int], tuple[int, int]],
        ) -> tuple[dict[str, Any], set[str], set[str], set[str], list[str]]:
    references = []
    reference_ids = []
    authors_per_work = []
    author_ids = set()
    primary_topics = []
    all_topics = []

    for work in works:
        work_references = work.get('referenced_works') or []
        references.append(len(work_references))
        reference_ids.extend(work_references)

        primary_topic = work.get('primary_topic') or {}
        primary_topic_id = short_id(primary_topic.get('id'))
        if primary_topic_id:
            primary_topics.append(primary_topic_id)

        for topic in work.get('topics') or []:
            topic_id = short_id(topic.get('id'))
            if topic_id:
                all_topics.append(topic_id)

        authorships = work.get('authorships') or []
        authors_per_work.append(len(authorships))
        for authorship in authorships:
            author_id = short_id((authorship.get('author') or {}).get('id'))
            if author_id:
                author_ids.add(author_id)

    abstract_records, abstracts_seen = count_abstracts(layer, year, abstract_counts)

    row = {
        'layer': layer.key,
        'fetch_mode': 'works',
        'year': year,
        'in_model_window': year >= MODEL_START_YEAR,
        'publication_count': len(works),
        'references_made': sum(references),
        'mean_references': mean(references) if references else '',
        'mean_authors': mean(authors_per_work) if authors_per_work else '',
        'unique_authors': len(author_ids),
        'primary_topic_entropy': entropy(primary_topics),
        'topic_entropy': entropy(all_topics),
        'abstract_coverage': divide_or_blank(abstracts_seen, abstract_records),
    }

    return_ids = {
        work.get('id')
        for work in works
        if work.get('id')
    }

    return row, author_ids, set(primary_topics), return_ids, reference_ids


def count_layer_row(layer: BoundaryLayer, year: int) -> dict[str, Any]:
    return {
        'layer': layer.key,
        'fetch_mode': 'counts',
        'year': year,
        'in_model_window': year >= MODEL_START_YEAR,
        'publication_count': read_count(layer, year),
    }


#%% field-year table
def build_layer_rows(
        history_start_year: int,
        start_year: int,
        end_year: int,
        abstract_counts: dict[tuple[str, int], tuple[int, int]],
        ) -> list[dict[str, Any]]:
    rows = []
    author_sets = defaultdict(dict)
    topic_sets = defaultdict(dict)
    work_ids = defaultdict(dict)
    references_by_year = defaultdict(dict)

    for layer in BOUNDARY_LAYERS:
        if layer.fetch_works and history_start_year < start_year:
            saved_tail = [
                int(path.name)
                for path in (RAW_DATA_DIR / 'works' / layer.key).iterdir()
                if path.is_dir() and history_start_year <= int(path.name) < start_year
            ]
            years = sorted(saved_tail) + list(range(start_year, end_year + 1))
        else:
            first_year = history_start_year if layer.fetch_works else start_year
            years = range(first_year, end_year + 1)

        for year in tqdm(years, desc=layer.key, unit='year'):
            if layer.fetch_works:
                works = read_work_records(layer, year)
                row, authors, topics, ids, references = work_layer_row(
                    layer,
                    year,
                    works,
                    abstract_counts,
                )
                author_sets[layer.key][year] = authors
                topic_sets[layer.key][year] = topics
                work_ids[layer.key][year] = ids
                references_by_year[layer.key][year] = references
            else:
                row = count_layer_row(layer, year)
                author_sets[layer.key][year] = set()
                topic_sets[layer.key][year] = set()
                work_ids[layer.key][year] = set()
                references_by_year[layer.key][year] = []

            rows.append(row)

    add_temporal_features(rows, author_sets, topic_sets, work_ids, references_by_year)
    return rows


def add_temporal_features(
        rows: list[dict[str, Any]],
        author_sets: dict[str, dict[int, set[str]]],
        topic_sets: dict[str, dict[int, set[str]]],
        work_ids: dict[str, dict[int, set[str]]],
        references_by_year: dict[str, dict[int, list[str]]],
        ) -> None:
    rows_by_layer = defaultdict(list)
    for row in rows:
        rows_by_layer[row['layer']].append(row)

    for layer_key, layer_rows in rows_by_layer.items():
        seen_authors = set()
        prior_work_ids = set()
        previous_topics = None
        previous_count = None
        cumulative_count = 0

        for row in sorted(layer_rows, key=lambda value: value['year']):
            year = row['year']
            publication_count = row['publication_count']
            cumulative_count += publication_count

            row['log_publication_growth'] = log_growth(publication_count, previous_count)
            row['cumulative_publication_count'] = cumulative_count

            authors = author_sets[layer_key][year]
            new_authors = authors - seen_authors
            row['new_author_share'] = divide_or_blank(len(new_authors), len(authors))
            seen_authors.update(authors)

            topics = topic_sets[layer_key][year]
            row['topic_turnover'] = jaccard_turnover(topics, previous_topics)

            if row['fetch_mode'] == 'counts':
                row['topic_turnover'] = ''
                row['prior_layer_reference_share'] = ''
                previous_topics = topics
                previous_count = publication_count
                continue

            internal_references = sum(
                1 for reference in references_by_year[layer_key][year]
                if reference in prior_work_ids
            )
            row['prior_layer_reference_share'] = divide_or_blank(
                internal_references,
                row['references_made'],
            )

            for work_id in work_ids[layer_key][year]:
                prior_work_ids.add(work_id)

            previous_topics = topics
            previous_count = publication_count


#%% external signals
def load_external_signals(
        path: Path,
        start_year: int,
        end_year: int,
        ) -> tuple[dict[int, dict[str, float]], list[str]]:
    signals_by_year = {year: {} for year in range(start_year, end_year + 1)}
    signal_names = []

    with path.open(newline='', encoding='utf-8') as file:
        for row in csv.DictReader(file):
            signal = row.get('signal') or ''
            if not signal:
                continue

            signal_names.append(signal)
            first_year = int(row.get('start_year') or start_year)

            for year in range(max(start_year, first_year), end_year + 1):
                signals_by_year[year][signal] = 1

    signal_names = sorted(set(signal_names))
    for year in signals_by_year:
        for signal in signal_names:
            signals_by_year[year].setdefault(signal, 0)

    return signals_by_year, signal_names


#%% final vector
def build_zeitgeist_rows(
        layer_rows: list[dict[str, Any]],
        external_signals: dict[int, dict[str, float]],
        signal_names: list[str],
        start_year: int,
        end_year: int,
        ) -> list[dict[str, Any]]:
    rows_by_layer_year = {
        (row['layer'], row['year']): row
        for row in layer_rows
    }

    zeitgeist_rows = []
    for year in range(start_year, end_year + 1):
        row = {'year': year}

        core = rows_by_layer_year[('core_nn', year)]
        adjacent = rows_by_layer_year[('adjacent_ml', year)]

        row['core_nn_publication_count'] = core.get('publication_count', '')
        row['core_nn_log_publication_growth'] = core.get('log_publication_growth', '')
        row['core_nn_prior_layer_reference_share'] = core.get(
            'prior_layer_reference_share',
            '',
        )
        row['core_nn_new_author_share'] = core.get('new_author_share', '')
        row['core_nn_topic_entropy'] = core.get('topic_entropy', '')
        row['adjacent_ml_publication_count'] = adjacent.get('publication_count', '')

        for signal in signal_names:
            row[signal] = external_signals.get(year, {}).get(signal, 0)

        zeitgeist_rows.append(row)

    return zeitgeist_rows


def add_prior_windows(rows: list[dict[str, Any]]) -> None:
    base_fields = [
        field for field in rows[0]
        if field != 'year'
    ]

    history = {field: [] for field in base_fields}
    for row in sorted(rows, key=lambda value: value['year']):
        for field in base_fields:
            previous_values = history[field]
            row[f'{field}_lag1'] = previous_values[-1] if previous_values else ''

            previous_three = [
                value for value in previous_values[-3:]
                if value != ''
            ]
            row[f'{field}_prior3_mean'] = (
                mean(previous_three) if previous_three else ''
            )

        # for year t this means t-3, t-2, t-1; no peeking at year t
        for field in base_fields:
            history[field].append(number_or_blank(row.get(field)))


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    fieldnames = list(rows[0])
    for row in rows[1:]:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)

    with output_path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction='ignore',
            lineterminator='\n',
        )
        writer.writeheader()
        writer.writerows(rows)


#%% main
def main() -> None:
    args = parse_args()
    # keep the checking table separate from the matrix that the model sees
    abstract_counts = read_abstract_counts(PROCESSED_DATA_DIR / 'inventory_works.csv')
    layer_rows = build_layer_rows(
        args.history_start_year,
        args.start_year,
        args.end_year,
        abstract_counts,
    )
    external_signals, signal_names = load_external_signals(
        args.external_file,
        args.start_year,
        args.end_year,
    )
    zeitgeist_rows = build_zeitgeist_rows(
        layer_rows,
        external_signals,
        signal_names,
        args.start_year,
        args.end_year,
    )
    add_prior_windows(zeitgeist_rows)

    model_rows = []
    for row in zeitgeist_rows:
        model_row = {'year': row['year']}
        for column in MODEL_FEATURE_COLUMNS:
            model_row[column] = row.get(column, '')
        model_rows.append(model_row)

    write_csv(layer_rows, args.layer_output)
    write_csv(model_rows, args.vector_output)

    print(f'wrote {args.layer_output} ({len(layer_rows)} rows)')
    print(f'wrote {args.vector_output} ({len(model_rows)} rows)')


if __name__ == '__main__':
    main()
