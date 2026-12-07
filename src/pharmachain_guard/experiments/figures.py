import numpy as np
import pandas as pd

from .. import state
from ..config import OUT
from ..state import experiment


@experiment('Data overview figure')
def figure_data_overview():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = state.BASE
    d = c.df
    lab = np.array(['Purged'] * len(d), dtype=object)
    lab[c.tr] = 'Train'
    lab[c.va] = 'Validation'
    lab[c.te] = 'Test'
    col = {'Train': '#0072B2', 'Validation': '#F0E442', 'Test': '#E69F00', 'Purged': '#999999'}
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    a, b, cc, dd = axs.ravel()
    mon = d.ref.dt.to_period('M')
    ct = pd.crosstab(mon, lab).reindex(columns=['Train', 'Validation', 'Test', 'Purged']).fillna(0)
    x = np.arange(len(ct))
    bot = np.zeros(len(ct))
    for s_ in ct.columns:
        a.bar(x, ct[s_].values, bottom=bot, width=1.0, color=col[s_], label=s_, linewidth=0)
        bot += ct[s_].values
    yrs = [i for i, p in enumerate(ct.index) if p.month == 1]
    a.set_xticks(yrs)
    a.set_xticklabels([str(ct.index[i].year) for i in yrs], rotation=45, ha='right')
    a.set_ylabel('Shipments per month')
    a.set_xlabel('Order year')
    a.set_ylim(0, max(bot) * 1.32)
    a.legend(frameon=False, ncol=4, loc='upper left', fontsize=6.8)
    a.set_title('Chronological split (purged)')
    a.text(-0.12, 1.05, '(a)', transform=a.transAxes, fontweight='bold')
    lo, hi = np.percentile(d.delay.iloc[c.tr], [1, 99])
    dl = d.delay.clip(lo, hi)
    bins = np.linspace(lo, hi, 60)
    b.hist(dl[dl <= 0], bins=bins, color='#56B4E9', label='On time or early')
    b.hist(dl[dl > 0], bins=bins, color='#E69F00', label='Late')
    b.axvline(0, color='k', lw=0.8, ls='--')
    b.set_xlabel('Delivery delay (days, winsorized 1-99%)')
    b.set_ylabel('Shipments')
    b.legend(frameon=False)
    b.set_title(f'Delay distribution (late share {100 * d.late.mean():.1f}%)')
    b.text(-0.12, 1.05, '(b)', transform=b.transAxes, fontweight='bold')
    for ax, k_, ttl, l in [(cc, 'mode', 'Late rate by shipment mode', '(c)'), (dd, 'group', 'Late rate by product group', '(d)')]:
        g = d.groupby(k_).late.agg(['mean', 'count']).sort_values('count', ascending=False).head(6).iloc[::-1]
        ax.barh(g.index, 100 * g['mean'], color='#0072B2')
        for i, (m_, n_) in enumerate(zip(g['mean'], g['count'])):
            ax.text(100 * m_ + 0.8, i, f'n={n_:,}', va='center', fontsize=6.5)
        ax.set_xlabel('Late deliveries (%)')
        ax.set_title(ttl)
        ax.set_xlim(0, max(5, 100 * g['mean'].max() * 1.3))
        ax.text(-0.12, 1.05, l, transform=ax.transAxes, fontweight='bold')
    fig.tight_layout()
    fig.savefig(f'{OUT}/fig02_data_overview_rev.pdf')
    fig.savefig(f'{OUT}/fig02_data_overview_rev.png', dpi=300)
    plt.close(fig)
