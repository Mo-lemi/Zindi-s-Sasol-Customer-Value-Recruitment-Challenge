"""Customer-level features computed strictly from transactions before a cutoff."""
import numpy as np
import pandas as pd

SCALE = 1_000_000  # label_rules stores _quantity/_amount as integers scaled by 1e6
EXCLUDED = {'Value added services', 'Print media', 'Carrier Bags'}


def add_columns(d, config):
    """One-off derived columns on the prepared transaction frame."""
    d = d.copy()
    d['qty'] = d._quantity / SCALE
    d['amt'] = d._amount / SCALE
    d['adj'] = d.ItemName.isin(config['adjustment_items'])
    d['cat'] = d.ItemCategoryLevel2
    d['is_fuel'] = d.cat.eq('Fuel') & d.LineItemType.eq('Sale_Fuel')
    d['in_scope'] = ~d.adj & d.cat.isin(
        [c for c, v in config['category_mapping'].items() if v['included']])
    d['nonfuel'] = d.in_scope & d.cat.ne('Fuel')
    d['qualifying'] = d.in_scope & (d._quantity > 0) & (d._amount > 0)
    return d


def build_features(d, cutoff, ids, config):
    t = pd.Timestamp(cutoff)
    h = d[d._time < t]
    days_before = (t - h._time).dt.total_seconds() / 86400
    h = h.assign(age=days_before.to_numpy())
    f = pd.DataFrame(index=pd.Index(ids, name='ID'))

    # Basket-level activity (all rows count toward eligibility)
    baskets = h.groupby('TransactionId').agg(ID=('ID', 'first'), age=('age', 'min'))
    g = baskets.groupby('ID').age
    f['n_baskets'] = g.size()
    f['recency_days'] = g.min()
    f['tenure_days'] = g.max()
    for w in (30, 90, 180):
        f[f'baskets_{w}d'] = baskets[baskets.age < w].groupby('ID').size()
    f['baskets_per_month'] = f.n_baskets / (f.tenure_days / 30.4).clip(lower=1)
    gaps = baskets.sort_values('age').groupby('ID').age.diff()
    f['mean_gap_days'] = gaps.groupby(baskets.ID).mean()
    f['std_gap_days'] = gaps.groupby(baskets.ID).std()
    f['recency_over_gap'] = f.recency_days / f.mean_gap_days.clip(lower=0.5)

    # Exact previous calendar quarter, mirroring the label definition
    prev_start = t - pd.DateOffset(months=3)
    in_prev = h._time >= prev_start
    fuel = h[h.is_fuel]
    nf = h[h.nonfuel]
    f['fuel_litres_prevq'] = fuel[in_prev[h.is_fuel]].groupby('ID').qty.sum()
    f['nonfuel_prevq'] = nf[in_prev[h.nonfuel]].groupby('ID').amt.sum()
    for w in (30, 60, 180, 365):
        f[f'fuel_litres_{w}d'] = fuel[fuel.age < w].groupby('ID').qty.sum()
        f[f'nonfuel_{w}d'] = nf[nf.age < w].groupby('ID').amt.sum()
    f['fuel_litres_all'] = fuel.groupby('ID').qty.sum()
    f['nonfuel_all'] = nf.groupby('ID').amt.sum()
    f['fuel_amt_prevq'] = fuel[in_prev[h.is_fuel]].groupby('ID').amt.sum()
    f['fuel_litres_per_month'] = f.fuel_litres_all / (f.tenure_days / 30.4).clip(lower=1)
    f['nonfuel_per_month'] = f.nonfuel_all / (f.tenure_days / 30.4).clip(lower=1)
    f['fuel_trend'] = f.fuel_litres_prevq.fillna(0) - (f.fuel_litres_180d.fillna(0) - f.fuel_litres_prevq.fillna(0))
    f['nonfuel_trend'] = f.nonfuel_prevq.fillna(0) - (f.nonfuel_180d.fillna(0) - f.nonfuel_prevq.fillna(0))
    fb = fuel.groupby('TransactionId').agg(ID=('ID', 'first'), qty=('qty', 'sum'), age=('age', 'min'))
    f['fuel_baskets_90d'] = fb[fb.age < 90].groupby('ID').size()
    f['litres_per_fuel_basket'] = fb.groupby('ID').qty.mean()
    f['fuel_recency_days'] = fb.groupby('ID').age.min()
    nb = nf[nf.qualifying].groupby('TransactionId').agg(ID=('ID', 'first'), age=('age', 'min'))
    f['nonfuel_baskets_90d'] = nb[nb.age < 90].groupby('ID').size()
    f['nonfuel_recency_days'] = nb.groupby('ID').age.min()
    for m in range(6):  # monthly lags of fuel volume / nonfuel spend
        lo, hi = t - pd.DateOffset(months=m + 1), t - pd.DateOffset(months=m)
        sel = (h._time >= lo) & (h._time < hi)
        f[f'fuel_m{m + 1}'] = h[sel & h.is_fuel].groupby('ID').qty.sum()
        f[f'nonfuel_m{m + 1}'] = h[sel & h.nonfuel].groupby('ID').amt.sum()

    # Store behaviour
    f['n_stores'] = h.groupby('ID').LocationId.nunique()
    top = h.groupby(['ID', 'LocationId']).TransactionId.nunique().groupby('ID')
    f['top_store_share'] = top.max() / f.n_baskets
    f['n_returns'] = h[(h._quantity < 0) & h.in_scope].groupby('ID').size()
    f['n_categories_ever'] = h[h.qualifying].groupby('ID').cat.nunique()
    f['n_categories_prevq'] = h[h.qualifying & in_prev].groupby('ID').cat.nunique()

    # Per-category history: drives the growth/adoption labels
    cats = sorted(c for c, v in config['category_mapping'].items() if v['included'])
    q = h[h.qualifying]
    ever = q.groupby(['ID', 'cat']).TransactionId.nunique().unstack()
    prev_spend = h[h.in_scope & in_prev].groupby(['ID', 'cat']).amt.sum().unstack()
    last_seen = q.groupby(['ID', 'cat']).age.min().unstack()
    all_spend = h[h.in_scope].groupby(['ID', 'cat']).amt.sum().unstack()
    per_cat = {}
    for c in cats:
        key = c.replace(' ', '_').replace('&', 'and')
        for name, table in [('baskets', ever), ('prevq', prev_spend), ('recency', last_seen), ('spend', all_spend)]:
            per_cat[f'cat_{name}_{key}'] = table[c] if c in table else np.nan
    f = pd.concat([f, pd.DataFrame(per_cat, index=f.index)], axis=1)

    count_cols = [c for c in f.columns if not c.endswith(('recency_days', '_gap_days', 'recency_over_gap'))
                  and not c.startswith(('cat_recency_', 'litres_per', 'top_store'))]
    f[count_cols] = f[count_cols].fillna(0)
    return f.assign(cutoff_month=t.month).astype('float64').copy()
