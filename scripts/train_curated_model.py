'''
Created on Thu Jun 11 2026
Updated on Tue Jun 16 2026
Updated on Mon Jul 27 2026

train the first curated-label model

inputs:
data/processed/prelim_model/zeitgeist_vector.csv
data/processed/prelim_model/field_year_labels.csv

outputs:
data/processed/prelim_model/curated_model_predictions.csv
data/processed/prelim_model/curated_model_metrics.csv

example:
python scripts/train_curated_model.py

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from kairos.data.config import PROCESSED_DATA_DIR


#%% parameters
PRELIM_MODEL_DIR         = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_VECTOR_FILE      = PRELIM_MODEL_DIR / 'zeitgeist_vector.csv'
DEFAULT_LABEL_FILE       = PRELIM_MODEL_DIR / 'field_year_labels.csv'
DEFAULT_PREDICTION_FILE  = PRELIM_MODEL_DIR / 'curated_model_predictions.csv'
DEFAULT_METRICS_FILE     = PRELIM_MODEL_DIR / 'curated_model_metrics.csv'

TARGET_COLUMN = 'curated_breakthrough_next_3y'

# these are exactly the columns written by build_zeitgeist_vector.py
# year is only for joining and temporal splitting; it is not an input feature
FEATURE_COLUMNS = (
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
    parser.add_argument('--vector-file', type=Path, default=DEFAULT_VECTOR_FILE)
    parser.add_argument('--label-file', type=Path, default=DEFAULT_LABEL_FILE)
    parser.add_argument('--prediction-file', type=Path, default=DEFAULT_PREDICTION_FILE)
    parser.add_argument('--metrics-file', type=Path, default=DEFAULT_METRICS_FILE)
    parser.add_argument('--first-test-year', type=int, default=1955)
    parser.add_argument('--include-curated-years', action='store_true')
    return parser.parse_args()


#%% data
def read_model_table(vector_file: Path, label_file: Path) -> pd.DataFrame:
    vector = pd.read_csv(vector_file)
    labels = pd.read_csv(label_file)
    table = vector.merge(labels, on='year', how='inner')

    for column in FEATURE_COLUMNS:
        table[column] = pd.to_numeric(table[column], errors='coerce')

    table[TARGET_COLUMN] = table[TARGET_COLUMN].astype(int)
    return table.sort_values('year').reset_index(drop=True)


#%% temporal model
def temporal_predictions(
        table: pd.DataFrame,
        first_test_year: int,
        exclude_curated_years: bool,
        ) -> tuple[list[dict[str, object]], list[str]]:
    features = list(FEATURE_COLUMNS)
    rows = []

    for test_year in table['year']:
        if test_year < first_test_year:
            continue

        train = table[table['year'] < test_year]
        test = table[table['year'] == test_year]
        if exclude_curated_years and int(test['curated_breakthrough'].iloc[0]) == 1:
            continue

        if train[TARGET_COLUMN].nunique() < 2:
            continue

        # otherwise the count columns swamp the 0/1 flags in the logit
        logit = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
            LogisticRegression(
                class_weight='balanced',
                max_iter=1000,
                random_state=0,
            ),
        )
        x_train = train[features]
        y_train = train[TARGET_COLUMN]
        x_test = test[features]

        logit.fit(x_train, y_train)

        rows.append({
            'year': int(test_year),
            'target': int(test[TARGET_COLUMN].iloc[0]),
            'historical_prevalence_score': float(y_train.mean()),
            'logit_score': float(logit.predict_proba(x_test)[0, 1]),
            'train_years': len(train),
            'train_positive_years': int(y_train.sum()),
            'curated_landmark_keys': test['curated_landmark_keys'].iloc[0],
            'next_curated_landmark_keys': test['next_curated_landmark_keys'].iloc[0],
        })

    return rows, features


def score_predictions(rows: list[dict[str, object]], features: list[str]) -> list[dict[str, object]]:
    y_true = [int(row['target']) for row in rows]
    outcome_prevalence = sum(y_true) / len(y_true)
    constant_scores = [outcome_prevalence] * len(rows)
    historical_scores = [float(row['historical_prevalence_score']) for row in rows]
    logit_scores = [float(row['logit_score']) for row in rows]

    return [
        {'metric': 'target', 'value': TARGET_COLUMN},
        {'metric': 'scored_years', 'value': len(rows)},
        {'metric': 'positive_scored_years', 'value': sum(y_true)},
        {'metric': 'feature_count', 'value': len(features)},
        {'metric': 'outcome_prevalence', 'value': outcome_prevalence},
        {
            'metric': 'constant_outcome_prevalence_average_precision',
            'value': average_precision_score(y_true, constant_scores),
        },
        {
            'metric': 'expanding_historical_prevalence_average_precision',
            'value': average_precision_score(y_true, historical_scores),
        },
        {'metric': 'full_vector_average_precision', 'value': average_precision_score(y_true, logit_scores)},
        {
            'metric': 'constant_outcome_prevalence_brier',
            'value': brier_score_loss(y_true, constant_scores),
        },
        {
            'metric': 'expanding_historical_prevalence_brier',
            'value': brier_score_loss(y_true, historical_scores),
        },
        {'metric': 'full_vector_brier', 'value': brier_score_loss(y_true, logit_scores)},
    ]


#%% files
def write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


#%% main
def main() -> None:
    args = parse_args()
    table = read_model_table(args.vector_file, args.label_file)
    prediction_rows, features = temporal_predictions(
        table,
        args.first_test_year,
        exclude_curated_years=not args.include_curated_years,
    )
    metric_rows = score_predictions(prediction_rows, features)

    write_csv(prediction_rows, args.prediction_file)
    write_csv(metric_rows, args.metrics_file)

    print('----- curated model')
    print(f'wrote {args.prediction_file} ({len(prediction_rows)} years)')
    print(f'wrote {args.metrics_file}')
    print(f'features used: {len(features)}')
    print(f'exact curated years excluded: {not args.include_curated_years}')
    print('curated anchors only; metric labels come next')

    for row in metric_rows:
        print(f'{row["metric"]}: {row["value"]}')


if __name__ == '__main__':
    main()
