'''
Created on Wed Jun 17 2026
Updated on Thu Jun 18 2026
Updated on Mon Jul 27 2026

audit the reviewed-label preliminary model

the historical-prevalence baseline was not a null

inputs:
data/processed/prelim_model/zeitgeist_vector.csv
data/processed/prelim_model/field_year_reviewed_labels.csv

outputs:
data/processed/prelim_model/reviewed_model_audit_metrics.csv
data/processed/prelim_model/reviewed_model_audit_average_precision.png
data/processed/prelim_model/reviewed_model_audit_average_precision_compact.png
data/processed/prelim_model/reviewed_model_score_timeline.png

example:
python scripts/audit_reviewed_model.py

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from kairos.data.config import PROCESSED_DATA_DIR


#%% parameters
PRELIM_MODEL_DIR          = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_VECTOR_FILE       = PRELIM_MODEL_DIR / 'zeitgeist_vector.csv'
DEFAULT_LABEL_FILE        = PRELIM_MODEL_DIR / 'field_year_reviewed_labels.csv'
DEFAULT_METRICS_FILE      = PRELIM_MODEL_DIR / 'reviewed_model_audit_metrics.csv'
DEFAULT_AP_FIGURE         = PRELIM_MODEL_DIR / 'reviewed_model_audit_average_precision.png'
DEFAULT_COMPACT_AP_FIGURE = (
    PRELIM_MODEL_DIR / 'reviewed_model_audit_average_precision_compact.png'
)
DEFAULT_TIMELINE_FIGURE   = PRELIM_MODEL_DIR / 'reviewed_model_score_timeline.png'

# t predicts t+1...t+3; adjacent rows share future years
# fewer independent observations than scored rows
TARGET_COLUMN = 'reviewed_breakthrough_next_3y'
POST_EVENT_COOLDOWN_YEARS = 3

# deliberately slower than the three-year outcome window
RECENT_EVENT_RATE_YEARS = 10
BLOCK_BOOTSTRAP_REPLICATES = 2000
# three-year blocks
BLOCK_BOOTSTRAP_TARGET_MEAN_BLOCK_YEARS = 3
BLOCK_BOOTSTRAP_SEED = 0

UNCERTAINTY_SCOPES = (
    'gap_years',
    'gap_years_event_free_training',
)

UNCERTAINTY_MODELS = (
    'publication_volume_plus_quadratic_spline_year',
    'full_vector',
    'quadratic_spline_year_plus_full_vector',
)

CORE_FEATURES = (
    'core_nn_publication_count_prior3_mean',
    'core_nn_log_publication_growth_prior3_mean',
    'core_nn_prior_layer_reference_share_prior3_mean',
    'core_nn_new_author_share_prior3_mean',
    'core_nn_topic_entropy_prior3_mean',
)

ADJACENT_FEATURES = (
    'adjacent_ml_publication_count_prior3_mean',
)

EXTERNAL_FEATURES = (
    'cuda_programming_available_lag1',
    'imagenet_dataset_available_lag1',
)

FULL_FEATURES = CORE_FEATURES + ADJACENT_FEATURES + EXTERNAL_FEATURES

# tuple: label, raw columns, detrend, quadratic year spline
# empty columns; expanding historical prevalence
MODEL_RUNS = (
    ('expanding_historical_prevalence', (), False, False),
    ('linear_year', ('year_index',), False, False),
    ('quadratic_spline_year', ('year_index',), False, True),
    (
        'reviewed_event_rate_prior10y',
        ('reviewed_event_rate_prior10y',),
        False,
        False,
    ),
    (
        'years_since_previous_reviewed_event',
        ('years_since_previous_reviewed_event',),
        False,
        False,
    ),
    ('publication_volume_plus_quadratic_spline_year', (
        'year_index',
        'core_nn_publication_count_prior3_mean',
        'adjacent_ml_publication_count_prior3_mean',
    ), False, True),
    # both external flags are constant in the primary scored years
    ('cuda_imagenet_availability', EXTERNAL_FEATURES, False, False),
    ('publication_volume_and_growth', (
        'core_nn_publication_count_prior3_mean',
        'core_nn_log_publication_growth_prior3_mean',
        'adjacent_ml_publication_count_prior3_mean',
    ), False, False),
    ('core_nn_field_state', CORE_FEATURES, False, False),
    ('field_state_without_cuda_imagenet', CORE_FEATURES + ADJACENT_FEATURES, False, False),
    ('full_without_publication_volume_or_growth', (
        'core_nn_prior_layer_reference_share_prior3_mean',
        'core_nn_new_author_share_prior3_mean',
        'core_nn_topic_entropy_prior3_mean',
        'cuda_programming_available_lag1',
        'imagenet_dataset_available_lag1',
    ), False, False),
    ('full_vector', FULL_FEATURES, False, False),
    ('linear_year_plus_full_vector', ('year_index',) + FULL_FEATURES, False, False),
    (
        'quadratic_spline_year_plus_full_vector',
        ('year_index',) + FULL_FEATURES,
        False,
        True,
    ),
    ('field_state_linearly_detrended', CORE_FEATURES + ADJACENT_FEATURES, True, False),
    ('full_vector_linearly_detrended', FULL_FEATURES, True, False),
)

DISPLAY_NAMES = {
    'constant_outcome_prevalence': 'constant outcome prevalence',
    'expanding_historical_prevalence': 'expanding historical prevalence',
    'linear_year': 'linear year',
    'quadratic_spline_year': 'quadratic spline year',
    'reviewed_event_rate_prior10y': 'prior 10y reviewed-event rate',
    'years_since_previous_reviewed_event': 'years since previous reviewed event',
    'publication_volume_plus_quadratic_spline_year': (
        'publication volume + quadratic year spline'
    ),
    'cuda_imagenet_availability': 'CUDA + ImageNet availability',
    'publication_volume_and_growth': 'publication volume + growth',
    'core_nn_field_state': 'core NN field state',
    'field_state_without_cuda_imagenet': 'field state without CUDA/ImageNet',
    'full_without_publication_volume_or_growth': 'full without volume/growth',
    'full_vector': 'full vector',
    'linear_year_plus_full_vector': 'linear year + full vector',
    'quadratic_spline_year_plus_full_vector': 'quadratic spline year + full vector',
    'field_state_linearly_detrended': 'field state, linearly detrended',
    'full_vector_linearly_detrended': 'full vector, linearly detrended',
}

FIGURE_FONT_FAMILY = 'mononoki'

COMPACT_AP_MODELS = (
    'expanding_historical_prevalence',
    'full_vector',
    'quadratic_spline_year',
    'quadratic_spline_year_plus_full_vector',
    'publication_volume_plus_quadratic_spline_year',
)


#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--vector-file', type=Path, default=DEFAULT_VECTOR_FILE)
    parser.add_argument('--label-file', type=Path, default=DEFAULT_LABEL_FILE)
    parser.add_argument('--metrics-file', type=Path, default=DEFAULT_METRICS_FILE)
    parser.add_argument('--ap-figure', type=Path, default=DEFAULT_AP_FIGURE)
    parser.add_argument(
        '--compact-ap-figure',
        type=Path,
        default=DEFAULT_COMPACT_AP_FIGURE,
    )
    parser.add_argument('--timeline-figure', type=Path, default=DEFAULT_TIMELINE_FIGURE)
    parser.add_argument('--first-test-year', type=int, default=1955)
    return parser.parse_args()


#%% data
def read_model_table(vector_file: Path, label_file: Path) -> pd.DataFrame:
    vector = pd.read_csv(vector_file)
    labels = pd.read_csv(label_file)
    table = vector.merge(labels, on='year', how='inner')
    table = table.sort_values('year').reset_index(drop=True)
    table['year_index'] = table['year'] - table['year'].min()

    for column in FULL_FEATURES + ('year_index',):
        table[column] = pd.to_numeric(table[column], errors='coerce')

    table[TARGET_COLUMN] = pd.to_numeric(table[TARGET_COLUMN], errors='coerce')
    table['reviewed_breakthrough'] = pd.to_numeric(
        table['reviewed_breakthrough'],
        errors='coerce',
    )

    # shift first: no event information from year t itself
    table['reviewed_event_rate_prior10y'] = (
        table['reviewed_breakthrough']
        .shift(1)
        .rolling(RECENT_EVENT_RATE_YEARS, min_periods=1)
        .mean()
    )

    years_since_previous = []
    previous_reviewed_year = None
    for _, row in table.iterrows():
        if previous_reviewed_year is None:
            years_since_previous.append(float('nan'))
        else:
            years_since_previous.append(int(row['year'] - previous_reviewed_year))

        if row['reviewed_breakthrough'] == 1:
            previous_reviewed_year = row['year']

    table['years_since_previous_reviewed_event'] = years_since_previous
    return table


#%% models
def detrend_features(
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: tuple[str, ...],
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()

    for feature in features:
        fill_value = train[feature].median()
        train_values = train[feature].fillna(fill_value)
        test_values = test[feature].fillna(fill_value)
        line = LinearRegression()

        # trend residual: unusually high or low for its historical moment
        line.fit(train[['year_index']], train_values)

        train[feature] = train_values - line.predict(train[['year_index']])
        test[feature] = test_values - line.predict(test[['year_index']])

    return train, test


def model_score(
        train: pd.DataFrame,
        test: pd.DataFrame,
        features: tuple[str, ...],
        detrend: bool,
        quadratic_spline_year: bool,
        ) -> float:
    y_train = train[TARGET_COLUMN].astype(int)

    # one historical positive share per test year
    if features == ():
        return float(y_train.mean())

    if detrend:
        train, test = detrend_features(train, test, features)

    x_train = train[list(features)]
    x_test = test[list(features)]

    if quadratic_spline_year:
        other_features = [feature for feature in features if feature != 'year_index']
        transformers = [
            (
                'year',
                make_pipeline(
                    SimpleImputer(strategy='median'),
                    SplineTransformer(
                        # four knots, degree 2, no bias: four smooth year columns
                        # linear edge extrapolation; every test year is beyond its training years
                        degree=2,
                        n_knots=4,
                        include_bias=False,
                        extrapolation='linear',
                    ),
                    StandardScaler(),
                ),
                ['year_index'],
            ),
        ]
        if other_features:
            transformers.append((
                'other',
                make_pipeline(
                    SimpleImputer(strategy='median'),
                    StandardScaler(),
                ),
                other_features,
            ))
        transform = ColumnTransformer(transformers)
    else:
        transform = make_pipeline(
            SimpleImputer(strategy='median'),
            StandardScaler(),
        )

    # balanced ranking fit; scores remain uncalibrated
    model = make_pipeline(
        transform,
        LogisticRegression(
            class_weight='balanced',
            # fixed L2 path across comparisons
            l1_ratio=0.0,
            C=1.0,
            solver='lbfgs',
            max_iter=1000,
            random_state=0,
        ),
    )
    model.fit(x_train, y_train)
    return float(model.predict_proba(x_test)[0, 1])


def audit_predictions(
        table: pd.DataFrame,
        first_test_year: int,
        scope: str,
        exclude_reviewed_test_years: bool,
        exclude_reviewed_train_years: bool,
        minimum_years_after_previous_reviewed_event: int,
        ) -> list[dict[str, object]]:
    rows = []

    for test_year in table['year']:
        if test_year < first_test_year:
            continue

        # earlier years with an observed t+1...t+3 target
        train = table[
            (table['year'] < test_year)
            & (table['reviewed_next_3y_observed'] == 1)
        ]

        # optional sensitivity: remove exact event years from training too
        if exclude_reviewed_train_years:
            train = train[train['reviewed_breakthrough'] != 1]

        test = table[table['year'] == test_year]
        if int(test['reviewed_next_3y_observed'].iloc[0]) != 1:
            continue

        # exact event year is already too late for the main question
        if (
                exclude_reviewed_test_years
                and int(test['reviewed_breakthrough'].iloc[0]) == 1
                ):
            continue

        years_since_previous = test['years_since_previous_reviewed_event'].iloc[0]
        if (
                minimum_years_after_previous_reviewed_event > 0
                and (
                    pd.isna(years_since_previous)
                    or (
                        int(years_since_previous)
                        <= minimum_years_after_previous_reviewed_event
                    )
                )
                ):
            continue

        if train[TARGET_COLUMN].nunique() < 2:
            continue

        for model_name, features, detrend, quadratic_spline_year in MODEL_RUNS:
            rows.append({
                'scope': scope,
                'model': model_name,
                'year': int(test_year),
                'target': int(test[TARGET_COLUMN].iloc[0]),
                'score': model_score(
                    train,
                    test,
                    features,
                    detrend,
                    quadratic_spline_year,
                ),
                # raw inputs, before spline expansion
                'input_column_count': len(features),
            })

    return rows


def stationary_block_indices(years: list[int], rng: random.Random) -> list[int]:
    indices = []
    current = rng.randrange(len(years))
    restart_probability = 1 / BLOCK_BOOTSTRAP_TARGET_MEAN_BLOCK_YEARS

    # contiguous blocks preserve some overlap dependence; omitted years break them
    for _ in years:
        indices.append(current)
        following = current + 1
        can_continue = (
            following < len(years)
            and years[following] == years[current] + 1
        )
        if can_continue and rng.random() > restart_probability:
            current = following
        else:
            current = rng.randrange(len(years))

    return indices


def paired_block_average_precision_interval(
        rows: pd.DataFrame,
        scope: str,
        model_name: str,
        ) -> tuple[float, float, int]:
    in_scope = rows[rows['scope'] == scope]
    scores = in_scope.pivot(index='year', columns='model', values='score').sort_index()

    targets = (
        in_scope[in_scope['model'] == 'quadratic_spline_year']
        .set_index('year')['target']
        .loc[scores.index]
        .astype(int)
    )
    years = [int(year) for year in scores.index]
    reference_scores = scores['quadratic_spline_year']
    model_scores = scores[model_name]

    rng = random.Random(BLOCK_BOOTSTRAP_SEED)
    differences = []
    attempts = 0

    # same sampled years for both models; fixed scores, no refitting
    while (
            len(differences) < BLOCK_BOOTSTRAP_REPLICATES
            and attempts < BLOCK_BOOTSTRAP_REPLICATES * 10
            ):
        attempts += 1
        indices = stationary_block_indices(years, rng)
        sampled_target = targets.iloc[indices]

        if sampled_target.nunique() < 2:
            continue

        differences.append(
            average_precision_score(sampled_target, model_scores.iloc[indices])
            - average_precision_score(sampled_target, reference_scores.iloc[indices])
        )

    # percentile interval across valid paired resamples
    interval = pd.Series(differences).quantile([0.025, 0.975])
    return float(interval.loc[0.025]), float(interval.loc[0.975]), len(differences)


def score_predictions(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    table = pd.DataFrame(rows)
    metric_rows = []

    for scope in table['scope'].drop_duplicates():
        in_scope = table[table['scope'] == scope]

        reference = in_scope[
            in_scope['model'] == 'expanding_historical_prevalence'
        ]
        y_true = reference['target'].astype(int)
        outcome_prevalence = float(y_true.mean())

        # tied reference; AP falls back to prevalence, with no temporal ordering
        constant_scores = [outcome_prevalence] * len(y_true)
        metric_rows.append({
            'scope': scope,
            'model': 'constant_outcome_prevalence',
            'input_column_count': 0,
            'evaluated_year_count': len(y_true),
            'positive_evaluated_year_count': int(y_true.sum()),
            'positive_evaluated_year_fraction': outcome_prevalence,
            'average_precision': average_precision_score(y_true, constant_scores),
            'brier_score': brier_score_loss(y_true, constant_scores),
        })

        # AP: ranking summary, higher is better; tied scores return to prevalence
        # Brier: mean((score - target) ** 2), lower is better; scores are uncalibrated
        for model_name, _, _, _ in MODEL_RUNS:
            group = in_scope[in_scope['model'] == model_name]
            scores = group['score'].astype(float)
            metric_rows.append({
                'scope': scope,
                'model': model_name,
                'input_column_count': int(group['input_column_count'].iloc[0]),
                'evaluated_year_count': len(group),
                'positive_evaluated_year_count': int(group['target'].sum()),
                'positive_evaluated_year_fraction': float(group['target'].mean()),
                'average_precision': average_precision_score(group['target'], scores),
                'brier_score': brier_score_loss(group['target'], scores),
            })

    metrics = pd.DataFrame(metric_rows)
    for scope in metrics['scope'].unique():
        in_scope = metrics['scope'] == scope

        # AP difference = model AP - reference AP, so positive values favour the model
        # Brier difference = model Brier - reference Brier, so negative values favour the model
        references = {
            'constant_outcome_prevalence': 'constant_outcome_prevalence',
            'expanding_historical_prevalence': 'expanding_historical_prevalence',
            'linear_year': 'linear_year',
            'quadratic_spline_year': 'quadratic_spline_year',
        }
        for reference_name, model_name in references.items():
            reference_row = metrics[
                in_scope
                & (metrics['model'] == model_name)
            ].iloc[0]
            metrics.loc[
                in_scope,
                f'average_precision_minus_{reference_name}',
            ] = (
                metrics.loc[in_scope, 'average_precision']
                - reference_row['average_precision']
            )
            metrics.loc[
                in_scope,
                f'brier_score_minus_{reference_name}',
            ] = (
                metrics.loc[in_scope, 'brier_score']
                - reference_row['brier_score']
            )

        if scope in UNCERTAINTY_SCOPES:
            for model_name in UNCERTAINTY_MODELS:
                low, high, replicates = paired_block_average_precision_interval(
                    table,
                    scope,
                    model_name,
                )
                model_row = in_scope & (metrics['model'] == model_name)
                metrics.loc[
                    model_row,
                    'average_precision_minus_quadratic_spline_year_'
                    'block_bootstrap_95pct_low',
                ] = low
                metrics.loc[
                    model_row,
                    'average_precision_minus_quadratic_spline_year_'
                    'block_bootstrap_95pct_high',
                ] = high
                metrics.loc[
                    model_row,
                    'block_bootstrap_valid_replicates',
                ] = str(replicates)
                metrics.loc[
                    model_row,
                    'block_bootstrap_target_mean_block_years',
                ] = str(BLOCK_BOOTSTRAP_TARGET_MEAN_BLOCK_YEARS)

    return metrics.where(pd.notna(metrics), '').to_dict('records')


#%% figures
def configure_figure_style() -> None:
    try:
        font_manager.findfont(FIGURE_FONT_FAMILY, fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError('Mononoki must be installed before figures can be written') from error

    plt.rcParams.update({
        'font.family': FIGURE_FONT_FAMILY,
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'axes.linewidth': 0.8,
        'savefig.facecolor': 'white',
    })


def plot_average_precision(metrics: list[dict[str, object]], path: Path) -> None:
    table = pd.DataFrame(metrics)
    gap = table[table['scope'] == 'gap_years']
    outcome_prevalence = gap.loc[
        gap['model'] == 'constant_outcome_prevalence',
        'average_precision',
    ].iloc[0]
    bars = gap[
        gap['model'] != 'constant_outcome_prevalence'
    ].sort_values('average_precision')

    fig, ax = plt.subplots(figsize=(11, 8.5))
    bar_container = ax.barh(
        bars['model'].map(DISPLAY_NAMES),
        bars['average_precision'],
        height=0.72,
        color='#4C78A8',
    )
    ax.axvline(
        outcome_prevalence,
        color='#D55E00',
        linewidth=1.5,
    )
    ax.bar_label(
        bar_container,
        labels=[f'{value:.3f}' for value in bars['average_precision']],
        padding=5,
        fontsize=8,
    )
    ax.annotate(
        f'constant outcome prevalence {outcome_prevalence:.3f}',
        xy=(outcome_prevalence, 1),
        xycoords=('data', 'axes fraction'),
        xytext=(0, 8),
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=8,
        color='#B54A00',
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel('average precision')
    ax.set_title('reviewed-label audit on gap years', loc='left', pad=28)
    ax.grid(axis='x', color='#D9D9D9', linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.35, right=0.97, top=0.88, bottom=0.09)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_compact_average_precision(
        metrics: list[dict[str, object]],
        path: Path,
        ) -> None:
    table = pd.DataFrame(metrics)
    gap = table[table['scope'] == 'gap_years']
    outcome_prevalence = gap.loc[
        gap['model'] == 'constant_outcome_prevalence',
        'average_precision',
    ].iloc[0]
    bars = (
        gap[gap['model'].isin(COMPACT_AP_MODELS)]
        .sort_values('average_precision')
    )
    colours = {
        'expanding_historical_prevalence': '#6F6F6F',
        'full_vector': '#0072B2',
        'quadratic_spline_year': '#009E73',
        'quadratic_spline_year_plus_full_vector': '#56B4E9',
        'publication_volume_plus_quadratic_spline_year': '#E69F00',
    }

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bar_container = ax.barh(
        bars['model'].map(DISPLAY_NAMES),
        bars['average_precision'],
        height=0.64,
        color=bars['model'].map(colours),
    )
    ax.axvline(
        outcome_prevalence,
        color='#D55E00',
        linewidth=1.5,
    )
    ax.bar_label(
        bar_container,
        labels=[f'{value:.3f}' for value in bars['average_precision']],
        padding=5,
        fontsize=8,
    )
    ax.annotate(
        f'constant outcome prevalence {outcome_prevalence:.3f}',
        xy=(outcome_prevalence, 1),
        xycoords=('data', 'axes fraction'),
        xytext=(0, 8),
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=8,
        color='#B54A00',
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel('average precision')
    ax.set_title('selected comparisons on gap years', loc='left', pad=28)
    ax.grid(axis='x', color='#D9D9D9', linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.39, right=0.96, top=0.82, bottom=0.14)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_timeline(rows: list[dict[str, object]], path: Path) -> None:
    table = pd.DataFrame(rows)
    gap = table[
        (table['scope'] == 'gap_years')
        & (table['model'].isin([
            'expanding_historical_prevalence',
            'linear_year',
            'quadratic_spline_year',
            'full_vector',
            'full_vector_linearly_detrended',
        ]))
    ]
    scores = gap.pivot(index='year', columns='model', values='score')
    targets = gap.groupby('year')['target'].first()
    outcome_prevalence = float(targets.mean())

    # NaN gaps keep unscored event years disconnected
    scores = scores.reindex(range(int(scores.index.min()), int(scores.index.max()) + 1))

    timeline_models = (
        ('full_vector', '#0072B2', 'o', '-'),
        ('full_vector_linearly_detrended', '#D55E00', 's', '-'),
        ('quadratic_spline_year', '#009E73', '^', '-'),
        ('linear_year', '#CC79A7', 'D', '-'),
        ('expanding_historical_prevalence', '#6F6F6F', 'x', '--'),
    )
    fig, (event_ax, ax) = plt.subplots(
        2,
        1,
        figsize=(11, 6.4),
        sharex=True,
        gridspec_kw={'height_ratios': [0.16, 1]},
    )

    positive_years = targets[targets == 1].index
    event_ax.scatter(
        positive_years,
        [0.5] * len(positive_years),
        marker='|',
        s=100,
        linewidths=1.4,
        color='black',
    )
    event_ax.set_title(
        'reviewed event in next 3y',
        loc='left',
        pad=1,
        fontsize=8,
    )
    event_ax.set_ylim(0, 1)
    event_ax.set_yticks([])
    event_ax.tick_params(axis='x', bottom=False, labelbottom=False)
    for spine in event_ax.spines.values():
        spine.set_visible(False)

    lines = []
    for model_name, colour, marker, linestyle in timeline_models:
        line, = ax.plot(
            scores.index,
            scores[model_name],
            marker=marker,
            markersize=4.5,
            linewidth=1.5,
            linestyle=linestyle,
            color=colour,
            label=DISPLAY_NAMES[model_name],
        )
        lines.append(line)

    prevalence_line = ax.axhline(
        outcome_prevalence,
        color='#9A9A9A',
        linestyle=':',
        linewidth=1.2,
        label=f'constant outcome prevalence ({outcome_prevalence:.3f})',
    )
    ax.set_ylim(-0.03, 1.03)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis='y', color='#E2E2E2', linewidth=0.5)
    ax.set_axisbelow(True)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    fig.suptitle(
        'reviewed-label scores on gap years',
        x=0.1,
        y=0.97,
        ha='left',
    )
    legend = fig.legend(
        handles=lines + [prevalence_line],
        loc='upper left',
        bbox_to_anchor=(0.095, 0.925),
        ncol=3,
        frameon=False,
        handlelength=2.4,
        columnspacing=1.7,
    )
    for label, colour in zip(
            legend.get_texts(),
            [model[1] for model in timeline_models] + ['#6F6F6F'],
            ):
        label.set_color(colour)

    ax.set_ylabel('model score')
    ax.set_xlabel('test year')
    fig.subplots_adjust(left=0.1, right=0.97, top=0.76, bottom=0.12, hspace=0.08)
    fig.savefig(path, dpi=200)
    plt.close(fig)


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

    rows = []

    # event years out of testing, retained in training
    rows.extend(audit_predictions(
        table=table,
        first_test_year=args.first_test_year,
        scope='gap_years',
        exclude_reviewed_test_years=True,
        exclude_reviewed_train_years=False,
        minimum_years_after_previous_reviewed_event=0,
    ))

    # event years out of training too
    rows.extend(audit_predictions(
        table=table,
        first_test_year=args.first_test_year,
        scope='gap_years_event_free_training',
        exclude_reviewed_test_years=True,
        exclude_reviewed_train_years=True,
        minimum_years_after_previous_reviewed_event=0,
    ))

    # event years left in testing
    rows.extend(audit_predictions(
        table=table,
        first_test_year=args.first_test_year,
        scope='all_years_with_observed_outcome',
        exclude_reviewed_test_years=False,
        exclude_reviewed_train_years=False,
        minimum_years_after_previous_reviewed_event=0,
    ))

    # three-year post-event cooldown
    rows.extend(audit_predictions(
        table=table,
        first_test_year=args.first_test_year,
        scope=f'gap_years_after_{POST_EVENT_COOLDOWN_YEARS}y_cooldown',
        exclude_reviewed_test_years=True,
        exclude_reviewed_train_years=False,
        minimum_years_after_previous_reviewed_event=POST_EVENT_COOLDOWN_YEARS,
    ))
    metrics = score_predictions(rows)

    write_csv(metrics, args.metrics_file)
    configure_figure_style()
    plot_average_precision(metrics, args.ap_figure)
    plot_compact_average_precision(metrics, args.compact_ap_figure)
    plot_timeline(rows, args.timeline_figure)

    print('----- reviewed model audit')
    print(f'wrote {args.metrics_file} ({len(metrics)} rows)')
    print(f'wrote {args.ap_figure}')
    print(f'wrote {args.compact_ap_figure}')
    print(f'wrote {args.timeline_figure}')
    for row in metrics:
        if row['scope'] in (
                'gap_years',
                f'gap_years_after_{POST_EVENT_COOLDOWN_YEARS}y_cooldown',
                ):
            print(
                f'{row["scope"]} / {row["model"]}: AP {row["average_precision"]:.3f}, '
                'AP-spline '
                f'{row["average_precision_minus_quadratic_spline_year"]:.3f}, '
                f'Brier {row["brier_score"]:.3f}'
            )


if __name__ == '__main__':
    main()
