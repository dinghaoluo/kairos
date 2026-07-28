'''
Created on 28 Jul 2026

inspect reviewed-label exposure and paper roles

@author: Dinghao Luo
'''

#%% imports
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from kairos.data.config import CURATION_DATA_DIR, PROCESSED_DATA_DIR


#%% parameters
PRELIM_MODEL_DIR = PROCESSED_DATA_DIR / 'prelim_model'
DEFAULT_REVIEW_FILE = CURATION_DATA_DIR / 'metric_label_candidate_review.csv'
DEFAULT_TYPE_FILE = CURATION_DATA_DIR / 'metric_label_keep_types.csv'
DEFAULT_LABEL_FILE = PRELIM_MODEL_DIR / 'field_year_reviewed_labels.csv'
DEFAULT_LAYER_FILE = PRELIM_MODEL_DIR / 'layer_year_features.csv'
DEFAULT_OUTPUT_FILE = PRELIM_MODEL_DIR / 'reviewed_label_exposure.csv'
DEFAULT_FIGURE_FILE = PRELIM_MODEL_DIR / 'reviewed_label_diagnostic.png'

FIGURE_FONT_FAMILY = 'mononoki'

ROLE_DISPLAY_NAMES = {
    'field_reorienting': 'field-reorienting',
    'enabling_method': 'enabling method',
    'consolidating_advance': 'consolidating advance',
    'application_or_refinement': 'application or refinement',
    'uncertain': 'uncertain',
}


#%% readers
def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def read_type_rows(path: Path) -> dict[str, dict[str, str]]:
    return {
        row['openalex_id']: row
        for row in read_rows(path)
    }


def write_rows(rows: list[dict[str, object]], path: Path) -> None:
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
            lineterminator='\n',
        )
        writer.writeheader()
        writer.writerows(rows)


#%% audit table
def build_rows(
        review_file: Path,
        type_file: Path,
        label_file: Path,
        layer_file: Path,
        ) -> list[dict[str, object]]:
    review = read_rows(review_file)
    type_by_id = read_type_rows(type_file)
    labels = {
        int(row['year']): row
        for row in read_rows(label_file)
    }
    core_counts = {
        int(row['year']): int(row['publication_count'])
        for row in read_rows(layer_file)
        if row['layer'] == 'core_nn'
    }

    candidate_counts = Counter()
    metric_keeps = Counter()
    metric_roles = defaultdict(Counter)
    metric_episodes = defaultdict(set)

    for row in review:
        if row['decision'] == 'keep':
            event_year = int(row['event_year'])
            metric_keeps[event_year] += 1
            typed = type_by_id[row['openalex_id']]
            metric_roles[event_year][typed['event_type']] += 1
            metric_episodes[event_year].add(typed['episode_id'])
        candidate_counts[int(row['publication_year'])] += 1

    rows = []
    for year in sorted(labels):
        label = labels[year]
        core_count = core_counts.get(year, 0)
        roles = metric_roles[year]
        metric_count = metric_keeps[year]
        candidate_count = candidate_counts[year]
        rows.append({
            'year': year,
            'core_publication_count': core_count,
            'metric_candidate_count': candidate_count,
            'metric_keep_count': metric_count,
            'metric_candidates_per_1000_core_papers': (
                1000 * candidate_count / core_count if core_count else ''
            ),
            'metric_keeps_per_1000_core_papers': (
                1000 * metric_count / core_count if core_count else ''
            ),
            'curated_anchor_count': int(label['reviewed_curated_count']),
            'reviewed_work_count': int(label['reviewed_work_count'] or 0),
            'reviewed_breakthrough': label['reviewed_breakthrough'],
            'reviewed_next_3y': label['reviewed_breakthrough_next_3y'],
            'field_reorienting_count': roles['field_reorienting'],
            'enabling_method_count': roles['enabling_method'],
            'consolidating_advance_count': roles['consolidating_advance'],
            'application_or_refinement_count': roles['application_or_refinement'],
            'uncertain_count': roles['uncertain'],
            'metric_episode_ids': '; '.join(sorted(metric_episodes[year])),
        })

    return rows


def print_summary(rows: list[dict[str, object]]) -> None:
    observed = [
        row for row in rows
        if row['reviewed_breakthrough'] != ''
    ]
    print('----- reviewed-label inspection')
    print(f'years: {len(rows)}')
    print(f'event-observed years: {len(observed)}')
    print(
        'metric keeps by role:',
        dict(Counter({
            role: sum(int(row[f'{role}_count']) for row in rows)
            for role in (
                'field_reorienting',
                'enabling_method',
                'consolidating_advance',
                'application_or_refinement',
                'uncertain',
            )
        })),
    )

    for start, end in ((1933, 1959), (1960, 1979), (1980, 1999), (2000, 2020)):
        group = [
            row for row in observed
            if start <= int(row['year']) <= end
        ]
        core = sum(int(row['core_publication_count']) for row in group)
        candidates = sum(int(row['metric_candidate_count']) for row in group)
        keeps = sum(int(row['metric_keep_count']) for row in group)
        events = sum(
            int(row['reviewed_breakthrough'] or 0)
            for row in group
        )
        print(
            f'{start}-{end}: papers {core}, candidates {candidates}, '
            f'keeps {keeps}, event years {events}'
        )


#%% figure
def configure_figure_style() -> None:
    try:
        font_manager.findfont(FIGURE_FONT_FAMILY, fallback_to_default=False)
    except ValueError as error:
        raise RuntimeError('Mononoki must be installed before figures can be written') from error

    plt.rcParams.update({
        'font.family': FIGURE_FONT_FAMILY,
        'font.size': 9,
        'axes.titlesize': 11,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'axes.linewidth': 0.8,
        'savefig.facecolor': 'white',
    })


def kept_type_rows(review_file: Path, type_file: Path) -> list[dict[str, str]]:
    keep_ids = {
        row['openalex_id']
        for row in read_rows(review_file)
        if row['decision'] == 'keep'
    }
    rows = [
        row for row in read_rows(type_file)
        if row['openalex_id'] in keep_ids
    ]
    if len(rows) != len(keep_ids):
        raise ValueError('every metric keep needs one role and episode')
    return rows


def plot_diagnostic(
        rows: list[dict[str, object]],
        review_file: Path,
        type_file: Path,
        path: Path,
        ) -> None:
    observed = [
        row for row in rows
        if row['reviewed_breakthrough'] != ''
        and int(row['core_publication_count']) > 0
    ]
    typed_keeps = kept_type_rows(review_file, type_file)
    role_counts = Counter(row['event_type'] for row in typed_keeps)
    episode_counts = Counter(row['episode_id'] for row in typed_keeps)
    total_keeps = len(typed_keeps)

    blue = '#0072B2'
    orange = '#D55E00'
    green = '#009E73'
    grey = '#6F6F6F'
    pale_grey = '#E6E6E6'

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 8.5),
        layout='constrained',
    )
    opportunity_ax, target_ax, role_ax, episode_ax = axes.flat

    core_counts = [int(row['core_publication_count']) for row in observed]
    candidate_counts = [int(row['metric_candidate_count']) for row in observed]
    opportunity_ax.scatter(
        core_counts,
        candidate_counts,
        s=26,
        color=blue,
        alpha=0.78,
        edgecolors='none',
    )
    max_core = max(core_counts)
    opportunity_ax.plot(
        [0, max_core],
        [0, max_core * 0.01],
        color=orange,
        linewidth=1.2,
        linestyle='--',
    )
    opportunity_ax.text(
        0.04,
        0.94,
        f'Pearson r = {correlation(core_counts, candidate_counts):.3f}',
        transform=opportunity_ax.transAxes,
        ha='left',
        va='top',
        color=grey,
    )
    opportunity_ax.text(
        0.04,
        0.84,
        'annual top 1%',
        transform=opportunity_ax.transAxes,
        ha='left',
        va='top',
        color=orange,
    )
    opportunity_ax.set_title('candidate count tracks publication volume', loc='left')
    opportunity_ax.set_xlabel('core NN papers in year')
    opportunity_ax.set_ylabel('metric candidates')
    opportunity_ax.grid(color='#DDDDDD', linewidth=0.5)
    opportunity_ax.set_axisbelow(True)

    year_rows = (
        ('reviewed_breakthrough', 'event year'),
        ('reviewed_next_3y', 'event in next 3y'),
    )
    for y, (field, _) in enumerate(year_rows):
        for row in rows:
            year = int(row['year'])
            value = row[field]
            if value == '':
                facecolor = 'white'
                hatch = '////'
                edgecolor = '#D5D5D5'
            else:
                facecolor = blue if int(value) == 1 else pale_grey
                hatch = None
                edgecolor = 'white'
            target_ax.add_patch(Rectangle(
                (year - 0.5, y - 0.32),
                1,
                0.64,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=0.35,
                hatch=hatch,
            ))
    target_ax.set_xlim(min(int(row['year']) for row in rows) - 0.5, max(int(row['year']) for row in rows) + 0.5)
    target_ax.set_ylim(len(year_rows) - 0.5, -0.5)
    target_ax.set_yticks(
        range(len(year_rows)),
        [label for _, label in year_rows],
    )
    target_ax.set_xticks([1940, 1960, 1980, 2000, 2020])
    target_ax.set_title('the next-3y target saturates after 1980', loc='left')
    target_ax.set_xlabel(
        'blue = positive; grey = negative; hatch = unobserved',
        color=grey,
        labelpad=8,
    )

    role_keys = tuple(ROLE_DISPLAY_NAMES)
    role_values = [role_counts[key] for key in role_keys]
    role_bars = role_ax.barh(
        [ROLE_DISPLAY_NAMES[key] for key in role_keys],
        role_values,
        color=(blue, green, '#56B4E9', orange, grey),
        height=0.68,
    )
    role_ax.bar_label(
        role_bars,
        labels=[
            f'{value} ({value / total_keeps:.0%})'
            for value in role_values
        ],
        padding=5,
        fontsize=8,
    )
    role_ax.invert_yaxis()
    role_ax.set_xlim(0, max(role_values) * 1.35)
    role_ax.set_title(
        f'only {role_counts["field_reorienting"]} of {total_keeps} keeps are field-reorienting',
        loc='left',
    )
    role_ax.set_xlabel('metric keeps')
    role_ax.grid(axis='x', color='#DDDDDD', linewidth=0.5)
    role_ax.set_axisbelow(True)

    episode_values = [
        episode_counts['2006_2020_deep_learning_expansion'],
        episode_counts['1985_2000_connectionist_expansion'],
    ]
    main_episode_count = sum(episode_values)
    episode_values.append(total_keeps - sum(episode_values))
    other_episode_count = len(episode_counts) - 2
    episode_labels = (
        'deep learning expansion, 2006-2020',
        'connectionist expansion, 1985-2000',
        f'other {other_episode_count} episodes',
    )
    episode_bars = episode_ax.barh(
        episode_labels,
        episode_values,
        color=(blue, orange, grey),
        height=0.68,
    )
    episode_ax.bar_label(
        episode_bars,
        labels=[
            f'{value} ({value / total_keeps:.0%})'
            for value in episode_values
        ],
        padding=5,
        fontsize=8,
    )
    episode_ax.invert_yaxis()
    episode_ax.set_xlim(0, max(episode_values) * 1.25)
    episode_ax.set_title(
        f'{main_episode_count} of {total_keeps} keeps belong to two expansion episodes',
        loc='left',
    )
    episode_ax.set_xlabel('metric keeps')
    episode_ax.grid(axis='x', color='#DDDDDD', linewidth=0.5)
    episode_ax.set_axisbelow(True)

    for ax in axes.flat:
        for spine in ('top', 'right'):
            ax.spines[spine].set_visible(False)

    fig.suptitle('reviewed-label exposure diagnostic', fontsize=15)
    fig.savefig(path, dpi=200)
    plt.close(fig)


#%% command line
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--review-file', type=Path, default=DEFAULT_REVIEW_FILE)
    parser.add_argument('--type-file', type=Path, default=DEFAULT_TYPE_FILE)
    parser.add_argument('--label-file', type=Path, default=DEFAULT_LABEL_FILE)
    parser.add_argument('--layer-file', type=Path, default=DEFAULT_LAYER_FILE)
    parser.add_argument('--output-file', type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument('--figure-file', type=Path, default=DEFAULT_FIGURE_FILE)
    return parser.parse_args()


#%% main
def main() -> None:
    args = parse_args()
    rows = build_rows(
        review_file=args.review_file,
        type_file=args.type_file,
        label_file=args.label_file,
        layer_file=args.layer_file,
    )
    write_rows(rows, args.output_file)
    configure_figure_style()
    plot_diagnostic(
        rows,
        review_file=args.review_file,
        type_file=args.type_file,
        path=args.figure_file,
    )
    print_summary(rows)
    print(f'wrote {args.output_file}')
    print(f'wrote {args.figure_file}')


if __name__ == '__main__':
    main()
