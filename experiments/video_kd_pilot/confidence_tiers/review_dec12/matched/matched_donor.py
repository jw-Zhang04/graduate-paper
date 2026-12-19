"""Construct a prospective matched-distance donor control using training mappings only.

Run python matched_donor.py --repo PATH_TO_REPOSITORY --out NEW_DIRECTORY.
No student fitting, evaluation scores, validation clips or holdout data are used.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from scipy.stats import spearmanr

MAPS = ('11231', '11232', '11233')
TOLERANCE = 1e-5


def initial_crossing(q, groups, tiers, donor, pairs):
    """Choose cross-tier recipient pairs while retaining each cross-group flag."""
    p = q[donor]
    dose = abs(q - p)
    cross_group = groups != groups[donor]
    a = np.flatnonzero((tiers == 0) & cross_group)
    b = np.flatnonzero((tiers == 1) & cross_group)
    da = abs(q[a, None, :] - p[b][None, :, :]) - dose[a, None, :]
    db = abs(q[b][None, :, :] - p[a, None, :]) - dose[b][None, :, :]
    invalid = ((groups[a, None] == groups[donor[b]][None, :]) |
               (groups[b][None, :] == groups[donor[a]][:, None]))
    objective = (np.mean(abs(da) + abs(db), axis=-1) / dose.mean()
                 + np.mean(da**2 + db**2, axis=-1) / np.mean(dose**2))
    # Dummy rows/columns and a forbidden dummy-dummy block enforce cardinality.
    cost = np.zeros((len(a) + len(b) - pairs,) * 2)
    cost[len(a):, len(b):] = np.inf
    cost[:len(a), :len(b)] = np.where(invalid, np.inf, objective)
    row, col = linear_sum_assignment(cost)
    selected = (row < len(a)) & (col < len(b))
    left, right = a[row[selected]], b[col[selected]]
    out = donor.copy()
    out[left], out[right] = donor[right], donor[left]
    return out


def refine(q, groups, tiers, donor, old_dose, seed):
    """Swap donors of same-tier recipients to match two pooled-view moments."""
    n = len(groups)
    rng = np.random.default_rng(seed)
    same = groups == groups[donor]
    distance = abs(q[:, None, :] - q[None, :, :])
    mean_abs = distance.mean(-1)
    mean_sq = (distance**2).mean(-1)
    rows = np.arange(n)
    target = np.array([old_dose.mean(), np.mean(old_dose**2)])
    a, b = np.triu_indices(n, k=1)
    allowed = (tiers[a] == tiers[b]) & ~same[a] & ~same[b]
    a, b = a[allowed], b[allowed]
    for _ in range(250):
        current = np.array([mean_abs[rows, donor].mean(), mean_sq[rows, donor].mean()])
        if (abs(current[0] - target[0]) < TOLERANCE and
                abs(np.sqrt(current[1]) - np.sqrt(target[1])) < TOLERANCE):
            return donor
        error = (current / target - 1) * [1, .5]
        if n > 300:
            index = rng.integers(0, len(a), 10000)
            left, right = a[index], b[index]
        else:
            left, right = a, b
        old_left, old_right = donor[left], donor[right]
        valid = (groups[left] != groups[old_right]) & (groups[right] != groups[old_left])
        def change(matrix):
            return (matrix[left, old_right] + matrix[right, old_left]
                    - matrix[left, old_left] - matrix[right, old_right]) / n
        score = ((error[0] + change(mean_abs) / target[0])**2
                 + (error[1] + .5 * change(mean_sq) / target[1])**2)
        score[~valid] = np.inf
        i = score.argmin()
        if score[i] < error @ error:
            donor[left[i]], donor[right[i]] = donor[right[i]], donor[left[i]]
    raise RuntimeError('No match at declared tolerance. Inspect before using this control.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verify-existing', action='store_true',
                        help='Audit frozen donor identities and cell statistics without replacing them.')
    args = parser.parse_args()
    pilot = args.repo / 'experiments/video_kd_pilot'
    root = pilot / 'confidence_tiers'
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    archive = pd.read_csv(root / 'audit/mapping_checks.csv')
    records = []
    for fold in range(4):
        data = pd.read_csv(root / f'mappings/fold{fold}.csv')
        assert data.clip_fold.ge(0).all() and data.clip_fold.ne(fold).all()
        path = out / f'candidate_fold{fold}.csv'
        if args.verify_existing:
            control = pd.read_csv(path)
            pd.testing.assert_frame_equal(control.drop(columns=list(MAPS)), data.drop(columns=list(MAPS)),
                                          rtol=0, atol=1e-13)
        else:
            if path.exists():
                raise FileExistsError(f"Use a new output folder or --verify-existing: {path}")
            control = data.copy()
        full = pd.read_csv(pilot / f'grouped_v2/rlvs_full/{fold}/donors.csv').set_index('clip')
        for label, group in data.groupby('label'):
            clips = pd.Index(group['clip'])
            q = expit((2 * label - 1) * group[['raw', 'flip']].to_numpy() / 2)
            np.testing.assert_allclose(q.mean(1), group.true_p_T2, atol=1e-13, rtol=0)
            tiers, groups = group.tier.to_numpy(), group.group.to_numpy()
            for key in MAPS:
                tier = clips.get_indexer(group[key])
                whole = clips.get_indexer(full.loc[clips, key])
                n = len(clips)
                for donor in (tier, whole):
                    assert np.array_equal(np.sort(donor), np.arange(n))
                    assert (donor != np.arange(n)).all()
                assert np.array_equal(tiers, tiers[tier])
                count = np.count_nonzero(tiers != tiers[whole])
                assert count % 2 == 0
                old = abs(q - q[tier])
                if args.verify_existing:
                    new = clips.get_indexer(control.loc[group.index, key])
                else:
                    new = initial_crossing(q, groups, tiers, tier, count // 2)
                    new = refine(q, groups, tiers, new, old, 20261212 + fold * 6 + label * 3 + int(key))
                assert np.array_equal(np.sort(new), np.arange(n)) and (new != np.arange(n)).all()
                assert np.array_equal(groups == groups[new], groups == groups[tier])
                assert np.count_nonzero(tiers != tiers[new]) == count
                control.loc[group.index, key] = clips.to_numpy()[new]
                row = dict(fold=fold, label=label, mapping=int(key), n=n,
                           mean_view_change_in_abs_shift=abs(abs(q - q[new]) - old).mean())
                for name, donor in [('shuffle', whole), ('tier', tier), ('matched', new)]:
                    dose = abs(q - q[donor])
                    stats = dict(crossing_tier=np.count_nonzero(tiers != tiers[donor]),
                                 crossing_group=np.count_nonzero(groups != groups[donor]),
                                 mae=dose.mean(), rms=np.sqrt(np.mean(dose**2)),
                                 spearman=spearmanr(q.mean(1), q[donor].mean(1)).statistic,
                                 pearson=np.corrcoef(q.ravel(), q[donor].ravel())[0, 1])
                    np.testing.assert_allclose(stats['rms']**2, 2 * q.var() * (1 - stats['pearson']), atol=2e-14)
                    if name != 'matched':
                        ref = archive[(archive.fold == fold) & (archive.label == label) &
                                      (archive.mapping == int(key)) & (archive.family == name)].iloc[0]
                        assert ref.crossing_tier == stats['crossing_tier']
                        assert ref.crossing_group == stats['crossing_group']
                        assert abs(ref.mean_abs_target_shift - stats['mae']) < 1e-12
                    row.update({name + '_' + k: v for k, v in stats.items()})
                records.append(row)
        if not args.verify_existing:
            control.to_csv(path, index=False)
    cells = pd.DataFrame(records)
    if args.verify_existing:
        pd.testing.assert_frame_equal(cells, pd.read_csv(out / 'cell_audit.csv'), rtol=0, atol=1e-12)
    else:
        cells.to_csv(out / 'cell_audit.csv', index=False)
    summary = dict(training_only=True, model_training_performed=False, validation_results_used=False,
                   assignments=int(cells.n.sum()), cells=len(cells), tolerance=TOLERANCE)
    for name in ['shuffle', 'tier', 'matched']:
        summary[name] = dict(crossing_tier=int(cells[name + '_crossing_tier'].sum()),
                             crossing_group=int(cells[name + '_crossing_group'].sum()),
                             mae=np.average(cells[name + '_mae'], weights=cells.n),
                             rms=np.sqrt(np.average(cells[name + '_rms']**2, weights=cells.n)),
                             mean_cell_spearman_weighted_by_assignments=np.average(cells[name + '_spearman'], weights=cells.n),
                             mean_cell_pearson_weighted_by_assignments=np.average(cells[name + '_pearson'], weights=cells.n))
    for metric in ('mae', 'rms'):
        diff = abs(cells['tier_' + metric] - cells['matched_' + metric]).max()
        assert diff < TOLERANCE
        summary['max_cell_absolute_gap_' + metric] = diff
    summary['mean_view_change_in_abs_shift'] = np.average(cells.mean_view_change_in_abs_shift, weights=cells.n)
    summary['meaning'] = 'Feasible donor assignment only. Student performance has not been measured.'
    result = json.dumps(summary, indent=2) + '\n'
    if not args.verify_existing:
        (out / 'summary.json').write_text(result)
    print(result)


if __name__ == '__main__':
    main()
