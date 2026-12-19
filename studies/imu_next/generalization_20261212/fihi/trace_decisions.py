"""Descriptive bookkeeping on the archived B-motion predictions, no refits."""
from pathlib import Path

import numpy as np
import pandas as pd

F = Path(__file__).resolve().parent
PHONE = F.parents[1] / 'partial_choice_20261212' / 'verification'
CELLS = ('BA', 'BB')


def read_fihi():
    d = pd.read_csv(F / 'records.csv')
    with np.load(F / 'movement.npz') as z:
        for k, v in [('record', d.record), ('roles', ['AA', 'BB', 'BA']),
                     ('representations', ['raw', 'center']), ('positions', ['original', 'moved'])]:
            np.testing.assert_array_equal(z[k], v)
        hit = z['pred'] == d.class_id.to_numpy()[None, None, None, None, :, None]
    assert hit.shape == (3, 2, 2, 30, 600, 2)
    assert (d.class_id.value_counts() == 30).all()  # Micro and macro recall coincide.
    rows = []
    for cell, idx in [('BA', 2), ('BB', 1)]:
        for m, name in enumerate(['raw', 'center']):
            before, after = hit[idx, m]
            rows.append([name, cell, before.mean()*100, after.mean()*100,
                         (~before & after).mean()*100, (before & ~after).mean()*100])
    return pd.DataFrame(rows, columns=['method', 'cell', 'recall_0', 'recall_high',
                                       'wrong_to_right', 'right_to_wrong'])


def main():
    phone = pd.read_csv(PHONE / 'crossed_transitions.csv')
    phone = phone[phone.scope.eq('macro') & phone.cell.isin(CELLS)]
    phone = phone.rename(columns={'recall_83': 'recall_high'})
    fihi = read_fihi()
    rows = pd.concat({'ExtraSensory': phone[fihi.columns], 'FiHi': fihi}, names=['data'])
    rows = rows.reset_index(level='data').set_index(['data', 'cell', 'method'])
    rows['initial_error'] = 100 - rows.recall_0
    # Recovery is a ratio of class-balanced totals, not a mean of class-wise ratios.
    rows['recovered_pct'] = 100*rows.wrong_to_right/rows.initial_error
    np.testing.assert_allclose(rows.recall_high-rows.recall_0, rows.wrong_to_right-rows.right_to_wrong,
                               rtol=0, atol=2e-8)
    out = []
    for data, pair in [('ExtraSensory', ['native', 'common_g']), ('FiHi', ['raw', 'center'])]:
        terms = []
        for cell in CELLS:
            t = rows.loc[(data, cell, slice(None)), :].droplevel([0, 1]).loc[pair]
            e, r = t.initial_error.to_numpy(), t.recovered_pct.to_numpy()/100
            b = t.right_to_wrong.to_numpy()
            gain = (t.recall_high-t.recall_0).to_numpy()
            # Symmetric two-factor identity for the difference of E*R.
            vals = [(e[0]-e[1])*r.mean(), (r[0]-r[1])*e.mean(), b[1]-b[0], gain[0]-gain[1]]
            terms.append(np.array(vals))
            out.append([data, cell, *vals])
        out.append([data, 'BA-BB', *(terms[0]-terms[1])])
    parts = pd.DataFrame(out, columns=['data', 'cell', 'initial_error_term', 'recovery_term',
                                       'minus_right_to_wrong', 'recall_gap_change'])
    np.testing.assert_allclose(parts.iloc[:, 2:5].sum(axis=1), parts.recall_gap_change, atol=2e-8)
    p = pd.read_csv(PHONE / 'crossed_transition_contrasts.csv')
    f = pd.read_csv(F / 'move_effects.csv')
    np.testing.assert_allclose(parts.loc[parts.cell == 'BA-BB', 'recall_gap_change'],
                               [p.query("contrast=='B_motion' and scope=='macro'").recall.item(),
                                f.query("contrast=='fixed_B' and metric=='accuracy'").change.item()],
                               rtol=0, atol=2e-8)
    rows.to_csv(F / 'trace_decisions.csv', float_format='%.12g')
    parts.to_csv(F / 'trace_recall.csv', index=False, float_format='%.12g')
    print(parts.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
