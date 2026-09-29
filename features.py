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
    for m in range(6):  # monthly lags of fuel volume / fuel rands / nonfuel spend
        lo, hi = t - pd.DateOffset(months=m + 1), t - pd.DateOffset(months=m)
        sel = (h._time >= lo) & (h._time < hi)
        f[f'fuel_m{m + 1}'] = h[sel & h.is_fuel].groupby('ID').qty.sum()
        f[f'fuel_amt_m{m + 1}'] = h[sel & h.is_fuel].groupby('ID').amt.sum()
        f[f'nonfuel_m{m + 1}'] = h[sel & h.nonfuel].groupby('ID').amt.sum()
        f[f'active_m{m + 1}'] = h[sel].groupby('ID').TransactionId.nunique()

    # Previous quarter against the customer's longer-run level (labels compare quarter to quarter)
    q2 = (h._time >= t - pd.DateOffset(months=6)) & ~in_prev
    fuel_amt = h[h.is_fuel].groupby('ID').amt
    f['fuel_amt_q2'] = h[q2 & h.is_fuel].groupby('ID').amt.sum()
    f['fuel_litres_q2'] = h[q2 & h.is_fuel].groupby('ID').qty.sum()
    f['nonfuel_q2'] = h[q2 & h.nonfuel].groupby('ID').amt.sum()
    quarters = (f.tenure_days.clip(upper=365) / 91.3).clip(lower=1)
    f['fuel_amt_per_q'] = h[h.is_fuel & (h.age < 365)].groupby('ID').amt.sum() / quarters
    f['nonfuel_per_q'] = f.nonfuel_365d / quarters
    f['fuel_amt_prevq_vs_q2'] = f.fuel_amt_prevq.fillna(0) - f.fuel_amt_q2.fillna(0)
    f['fuel_amt_prevq_vs_avg'] = f.fuel_amt_prevq.fillna(0) - f.fuel_amt_per_q.fillna(0)
    f['fuel_amt_ratio_avg'] = (f.fuel_amt_prevq.fillna(0) + 50) / (f.fuel_amt_per_q.fillna(0) + 50)
    f['nonfuel_prevq_vs_avg'] = f.nonfuel_prevq.fillna(0) - f.nonfuel_per_q.fillna(0)
    f['fuel_price_prevq'] = f.fuel_amt_prevq / f.fuel_litres_prevq.replace(0, np.nan)
    f['fuel_amt_max_basket'] = fuel_amt.max()
    f['fuel_baskets_prevq'] = fb[fb.age < (t - prev_start).days].groupby('ID').size()
    f['months_active_6'] = sum(f[f'active_m{m + 1}'].fillna(0).gt(0) for m in range(6))

    # Regularity: weekly rhythm over the last 13 weeks and typical gap between fill-ups
    recent13 = fuel[fuel.age < 91]
    weekly = recent13.groupby(['ID', (recent13.age // 7).astype(int)]).qty.sum().unstack(fill_value=0)
    weekly = weekly.reindex(columns=range(13), fill_value=0)
    f['weeks_active_13'] = weekly.gt(0).sum(axis=1)
    f['weekly_litres_cv'] = weekly.std(axis=1) / weekly.mean(axis=1).replace(0, np.nan)
    fuel_gaps = fb.sort_values('age').groupby('ID').age.diff()
    f['fuel_gap_median'] = fuel_gaps.groupby(fb.ID).median()
    f['fuel_recency_over_gap'] = f.fuel_recency_days / f.fuel_gap_median.clip(lower=0.5)

    # Same season last year: the outcome window shifted back 12 months, and the quarter before it.
    # Left missing when the release does not cover the window, so the model can tell "no data" from "no spend".
    data_start = d._time.min()
    for name, lo_m, hi_m in [('ly', 12, 9), ('ly_prev', 15, 12)]:
        lo, hi = t - pd.DateOffset(months=lo_m), t - pd.DateOffset(months=hi_m)
        if lo < data_start:
            continue
        sel = (h._time >= lo) & (h._time < hi)
        f[f'fuel_litres_{name}'] = h[sel & h.is_fuel].groupby('ID').qty.sum().reindex(f.index, fill_value=0)
        f[f'fuel_amt_{name}'] = h[sel & h.is_fuel].groupby('ID').amt.sum().reindex(f.index, fill_value=0)
        f[f'nonfuel_{name}'] = h[sel & h.nonfuel].groupby('ID').amt.sum().reindex(f.index, fill_value=0)
        f[f'baskets_{name}'] = h[sel].groupby('ID').TransactionId.nunique().reindex(f.index, fill_value=0)
    for c in ('fuel_litres', 'fuel_amt', 'nonfuel', 'baskets'):
        if f'{c}_ly' not in f:
            f[f'{c}_ly'] = np.nan
        if f'{c}_ly_prev' not in f:
            f[f'{c}_ly_prev'] = np.nan
    f['fuel_litres_ly_growth'] = f.fuel_litres_ly - f.fuel_litres_ly_prev
    f['fuel_amt_ly_growth'] = f.fuel_amt_ly - f.fuel_amt_ly_prev
    f['nonfuel_ly_growth'] = f.nonfuel_ly - f.nonfuel_ly_prev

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
    q2_spend = h[h.in_scope & q2].groupby(['ID', 'cat']).amt.sum().unstack()
    year_spend = h[h.in_scope & (h.age < 365)].groupby(['ID', 'cat']).amt.sum().unstack()
    per_cat = {}
    for c in cats:
        key = c.replace(' ', '_').replace('&', 'and')
        for name, table in [('baskets', ever), ('prevq', prev_spend), ('recency', last_seen), ('spend', all_spend),
                            ('q2', q2_spend), ('year', year_spend)]:
            per_cat[f'cat_{name}_{key}'] = table[c] if c in table else np.nan
    f = pd.concat([f, pd.DataFrame(per_cat, index=f.index)], axis=1)

    # Label logic as features: if next quarter reverts to the customer's average quarter, which
    # categories would pass the growth thresholds, and by how much?
    def grid(table):
        return table.reindex(index=f.index, columns=cats).fillna(0)
    prev_m, bought = grid(prev_spend), grid(ever).gt(0)
    avg_q = grid(year_spend).div(quarters, axis=0)
    inc = (avg_q - prev_m).where(bought)
    qual = bought & (avg_q - prev_m >= config['growth_min_rand']) & \
        (avg_q > prev_m.clip(lower=0) * (1 + config['growth_min_relative']))
    groups = {'fuel': 'Fuel', 'bev': 'Beverages', 'fnb': 'Food & beverage', 'other': 'Other'}
    group_of = {c: config['category_mapping'][c]['Existing-category growth'] for c in cats}
    grp = {}
    best = pd.Series(0.0, index=f.index)
    best_group = pd.Series(0, index=f.index)
    for code, (key, label) in enumerate(groups.items(), start=1):
        cols = [c for c in cats if group_of[c] == label]
        grp[f'grp_{key}_inc_max'] = inc[cols].max(axis=1)
        grp[f'grp_{key}_qual_n'] = qual[cols].sum(axis=1)
        grp[f'grp_{key}_prevq'] = prev_m[cols].sum(axis=1)
        grp[f'grp_{key}_q2'] = grid(q2_spend)[cols].sum(axis=1)
        grp[f'grp_{key}_avgq'] = avg_q[cols].sum(axis=1)
        top = inc[cols].where(qual[cols]).max(axis=1).fillna(0)
        best_group = best_group.where(top <= best, code)
        best = best.where(top <= best, top)
    grp['heur_best_inc'] = best
    grp['heur_best_group'] = best_group
    grp['heur_qual_n'] = qual.sum(axis=1)
    f = pd.concat([f, pd.DataFrame(grp, index=f.index)], axis=1)

    count_cols = [c for c in f.columns if not c.endswith(('recency_days', '_gap_days', 'recency_over_gap',
                                                          '_ly', '_ly_prev', '_ly_growth', '_inc_max'))
                  and not c.startswith(('cat_recency_', 'litres_per', 'top_store', 'fuel_price',
                                        'weekly_litres_cv', 'fuel_gap_median'))]
    f[count_cols] = f[count_cols].fillna(0)
    extra = pd.concat([store_features(h, f.index), habit_features(h, f.index), product_features(h, f.index),
                       fill_features(h, f.index)], axis=1)
    return pd.concat([f, extra], axis=1).astype('float64').copy().assign(cutoff_month=float(t.month))


# Extra features, prefixed x_, used by the CLV regressors only (the Opportunity classifier did not gain from them)

def store_features(h, ids):
    """Health of the customer's main store: closures, trend, and how many of its customers recently lapsed."""
    b = h.groupby('TransactionId').agg(ID=('ID', 'first'), loc=('LocationId', 'first'), age=('age', 'min'))
    main = b.groupby(['ID', 'loc']).size().reset_index(name='n').sort_values(['ID', 'n'])
    main = main.drop_duplicates('ID', keep='last').set_index('ID')['loc']
    s = b.groupby('loc').agg(store_last=('age', 'min'), store_first=('age', 'max'))
    s['store_b30'] = b[b.age < 30].groupby('loc').size()
    s['store_b90'] = b[b.age < 90].groupby('loc').size()
    s['store_b90_180'] = b[(b.age >= 90) & (b.age < 180)].groupby('loc').size()
    s = s.fillna({'store_b30': 0, 'store_b90': 0, 'store_b90_180': 0})
    s['store_trend'] = (s.store_b90 + 5) / (s.store_b90_180 + 5)
    s['store_trend30'] = (3 * s.store_b30 + 5) / (s.store_b90 + 5)
    # Lapse rate: customers seen at the store 3-6 months ago with no basket anywhere in the last 3 months
    seen = b[(b.age >= 91) & (b.age < 182)][['ID', 'loc']].drop_duplicates()
    seen['lapsed'] = ~seen.ID.isin(set(b[b.age < 91].ID))
    s['store_lapse'] = seen.groupby('loc').lapsed.mean()
    s['store_lapse_n'] = seen.groupby('loc').size()
    s['store_active_share'] = b[b.age < 30].groupby('loc').ID.nunique() / b[b.age < 180].groupby('loc').ID.nunique()
    f = s.reindex(main.reindex(ids).to_numpy())
    f.index = ids
    rec = b[b.age < 91]
    f['main_share_90d'] = rec['loc'].eq(rec.ID.map(main)).groupby(rec.ID).mean()
    return f.add_prefix('x_')


def habit_features(h, ids):
    """When the customer shops: time of day, weekends, weekday commuting peak, distinct days."""
    b = h.groupby('TransactionId').agg(ID=('ID', 'first'), time=('_time', 'first'), age=('age', 'min'))
    hour = b.time.dt.hour + b.time.dt.minute / 60
    dow = b.time.dt.dayofweek
    g = b.assign(hour=hour, wkend=dow >= 5, peak=hour.between(5.5, 9) & (dow < 5), night=(hour >= 20) | (hour < 5),
                 day=b.time.dt.normalize(), dow=dow).groupby('ID')
    f = pd.DataFrame(index=ids)
    f['hour_mean'] = g.hour.mean()
    f['hour_std'] = g.hour.std()
    f['wkend_share'] = g.wkend.mean()
    f['peak_share'] = g.peak.mean()
    f['night_share'] = g.night.mean()
    f['days_active'] = g.day.nunique()
    f['days_active_90d'] = b[b.age < 91].assign(day=lambda x: x.time.dt.normalize()).groupby('ID').day.nunique()
    f['dow_n'] = g.dow.nunique()
    return f.add_prefix('x_')


def product_features(h, ids):
    """Fuel grade, promotion use and the breadth of non-fuel products bought."""
    f = pd.DataFrame(index=ids)
    fuel = h[h.is_fuel]
    f['diesel_share'] = fuel.ItemCategoryLevel3.str.contains('Diesel', case=False).groupby(fuel.ID).mean()
    f['fuel_premium_share'] = fuel.ItemName.str.contains('95|DIESEL 10', case=False).groupby(fuel.ID).mean()
    mod = pd.to_numeric(h.TotalModifierAmount, errors='coerce').fillna(0)
    f['promo_share'] = mod.ne(0).groupby(h.ID).mean()
    f['promo_amt'] = mod.groupby(h.ID).sum()
    nf = h[h.nonfuel & h.qualifying]
    f['nf_items_per_basket'] = nf.groupby('ID').size() / nf.groupby('ID').TransactionId.nunique()
    f['n_products'] = nf.groupby('ID').StockItemId.nunique()
    f['last_basket_amt'] = h.sort_values('_time').groupby('ID').TransactionTotalInclAmount.last().astype(float)
    return f.add_prefix('x_')


def fill_features(h, ids):
    """Fill-up timing against the customer's usual rhythm, and their history of lapsing and returning."""
    f = pd.DataFrame(index=ids)
    fuel = h[h.is_fuel]
    # One fill-up per customer per day: several fuel transactions in one visit would shrink the gaps
    fb = fuel.assign(day=fuel._time.dt.normalize()).groupby(['ID', 'day']).agg(
        qty=('qty', 'sum'), amt=('amt', 'sum'), age=('age', 'min')).reset_index().sort_values(['ID', 'age'])
    for w in (7, 14):
        f[f'fuel_litres_{w}d'] = fb[fb.age < w].groupby('ID').qty.sum()
    rank = fb.groupby('ID').cumcount()
    last, second = fb[rank == 0].set_index('ID'), fb[rank == 1].set_index('ID')
    f['last_fill_litres'] = last.qty
    f['last_fill_amt'] = last.amt
    f['last_gap'] = second.age - last.age
    med_gap = fb.groupby('ID').age.diff().groupby(fb.ID).median()
    exp_fills = (91.3 / med_gap.clip(lower=1)).reindex(ids)
    f['fills_vs_expected'] = fb[fb.age < 91.3].groupby('ID').size().reindex(ids).fillna(0) / exp_fills
    f['exp_fills_next_q'] = exp_fills
    f['mean_fill_litres_365'] = fb[fb.age < 365].groupby('ID').qty.mean()
    f['exp_litres_next_q'] = f.exp_fills_next_q * f.mean_fill_litres_365
    # Linear trend of monthly litres over the last 6 months, relative to the customer's mean
    months = np.floor(fb.age / 30.4).astype(int)
    m = fb[months < 6].assign(m=months[months < 6]).groupby(['ID', 'm']).qty.sum().unstack(fill_value=0)
    m = m.reindex(columns=range(6), fill_value=0)
    xc = -np.arange(6.0) + 2.5
    f['litres_slope6'] = pd.Series((m.values - m.values.mean(1, keepdims=True)) @ xc / (xc ** 2).sum()
                                   / (m.values.mean(1) + 10), index=m.index)
    b = h.groupby('TransactionId').agg(ID=('ID', 'first'), age=('age', 'min')).sort_values(['ID', 'age'])
    gap = b.groupby('ID').age.diff()
    f['n_returns_60d'] = b[gap > 60].groupby('ID').size()
    f['max_gap'] = gap.groupby(b.ID).max()
    f['gap_p90'] = gap.groupby(b.ID).quantile(0.9)
    f['recency_over_maxgap'] = b.groupby('ID').age.min() / f.max_gap.clip(lower=1)
    f['active_month_ratio'] = (h.assign(mo=h._time.dt.to_period('M')).groupby('ID').mo.nunique()
                               / (h.groupby('ID').age.max() / 30.4).clip(lower=1))
    f[['fuel_litres_7d', 'fuel_litres_14d', 'n_returns_60d']] = f[['fuel_litres_7d', 'fuel_litres_14d',
                                                                    'n_returns_60d']].fillna(0)
    return f.add_prefix('x_')
