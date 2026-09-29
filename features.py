"""Customer-level features computed strictly from transactions before a cutoff."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln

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
    f = pd.concat([f, extra_features(d, h, t, f.index, config)], axis=1)
    return f.assign(cutoff_month=t.month).astype('float64').copy()


# ---------------------------------------------------------------------------------------------------------------
# Extra feature groups for the CLV regressors (train.REG_EXTRA picks which target uses which):
#   bg_  BG/NBD and Gamma-Gamma customer-value models
#   hr_  the growth rule applied to the customer's own past quarters
#   tm_  time of day and day of week


def bgnbd_fit(x, tx, T):
    """Maximum-likelihood BG/NBD parameters (r, alpha, a, b) from repeat purchases x, recency tx and age T."""
    def nll(log_params):
        r, alpha, a, b = np.exp(log_params)
        a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
        a2 = betaln(a, b + x) - betaln(a, b) - (r + x) * np.log(alpha + T)
        with np.errstate(invalid='ignore'):
            a3 = np.where(x > 0, betaln(a + 1, np.maximum(b + x - 1, 1e-9)) - betaln(a, b)
                          - (r + x) * np.log(alpha + tx), -np.inf)
        return -(a1 + np.logaddexp(a2, a3)).sum()
    res = minimize(nll, np.zeros(4), method='L-BFGS-B', bounds=[(-6, 6)] * 4)
    return np.exp(res.x)


def bgnbd_predict(params, x, tx, T, horizon):
    """P(customer still active) and expected purchases in the next `horizon` time units.

    Expected purchases use P(alive) x posterior purchase rate (r + x) / (alpha + T) x horizon. The exact
    formula needs a hypergeometric function that overflows for customers with hundreds of visits.
    """
    r, alpha, a, b = params
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        ratio = np.where(x > 0, a / np.maximum(b + x - 1, 1e-9) * ((alpha + T) / (alpha + tx)) ** (r + x), 0.0)
        p_alive = 1 / (1 + ratio)
    return p_alive, p_alive * (r + x) / (alpha + T) * horizon


def gamma_gamma(n, mean_value):
    """Gamma-Gamma expected value per purchase, shrinking each customer's mean towards the population's."""
    fit = (n >= 2) & (mean_value > 0)
    x, m = n[fit], mean_value[fit]

    def nll(log_params):
        p, q, g = np.exp(log_params)
        return -(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(g) + (p * x - 1) * np.log(m)
                 + p * x * np.log(x) - (p * x + q) * np.log(g + m * x)).sum()
    p, q, g = np.exp(minimize(nll, np.zeros(3), method='L-BFGS-B', bounds=[(-6, 8)] * 3).x)
    if q <= 1:
        return np.where(mean_value > 0, mean_value, np.nan)
    return np.where(mean_value > 0, p * (g + n * mean_value) / (p * n + q - 1), np.nan)


def customer_value_features(visits, ids, prefix, value=None):
    """BG/NBD (and Gamma-Gamma when a per-visit value is given) features from one kind of visit."""
    by = visits.groupby('ID')
    n = by.size().reindex(ids)
    first, last = by.age.max().reindex(ids), by.age.min().reindex(ids)
    have = n.notna().to_numpy()
    x = (n - 1).to_numpy()[have]
    T_ = first.to_numpy()[have] / 7 + 1 / 7          # weeks since first visit (a day's grace)
    tx = (first - last).to_numpy()[have] / 7
    params = bgnbd_fit(x, tx, T_)
    p_alive, expected = bgnbd_predict(params, x, tx, T_, 13)
    out = pd.DataFrame(index=ids)
    out[f'{prefix}_palive'] = np.nan
    out[f'{prefix}_exp13w'] = np.nan
    out.loc[have, f'{prefix}_palive'] = p_alive
    out.loc[have, f'{prefix}_exp13w'] = expected
    if value is not None:
        mean_value = by[value].mean().reindex(ids).to_numpy()[have]
        per_visit = gamma_gamma(n.to_numpy()[have], mean_value)
        out[f'{prefix}_value'] = np.nan
        out.loc[have, f'{prefix}_value'] = per_visit
        out[f'{prefix}_exp_value13w'] = out[f'{prefix}_exp13w'] * out[f'{prefix}_value']
    return out


def past_growth_features(h, t, ids, data_start, config):
    """The growth rule applied to the customer's own history, over rolling quarter pairs in the last year."""
    edges = [t - pd.DateOffset(months=m) for m in range(15, -1, -1)]      # 15 monthly bins, oldest first
    edge_array = np.array(edges, dtype='datetime64[ns]')
    covered = np.array([lo >= data_start for lo in edges[:-1]])
    first_month = np.searchsorted(edge_array, h.groupby('ID')._time.min().reindex(ids).to_numpy(), side='right') - 1
    month = np.searchsorted(edge_array, h._time.to_numpy(), side='right') - 1
    h = h.assign(month=month)[(month >= 0) & (month < 15)]

    def monthly(rows, col):
        return rows.groupby(['ID', 'month'])[col].sum().unstack(fill_value=0).reindex(
            index=ids, columns=range(15), fill_value=0).to_numpy()
    fuel = monthly(h[h.is_fuel], 'amt')
    store = monthly(h[h.nonfuel], 'amt')
    active = monthly(h[h.qualifying].assign(one=1), 'one')
    rand, rel = config['growth_min_rand'], 1 + config['growth_min_relative']
    grow_f, drop_f, grow_s, idle, ratio = [], [], [], [], []
    for end in range(14, 8, -1):                 # quarter A ends at month bin `end`; quarter B is the 3 before it
        a, b = slice(end - 2, end + 1), slice(end - 5, end - 2)
        ok = covered[end - 5:end + 1].all() & (first_month < end - 2)
        fa, fb, sa, sb = fuel[:, a].sum(1), fuel[:, b].sum(1), store[:, a].sum(1), store[:, b].sum(1)
        grow_f.append(np.where(ok, (fa - fb >= rand) & (fa > np.maximum(fb, 0) * rel), np.nan))
        drop_f.append(np.where(ok, fa < 0.8 * fb, np.nan))
        grow_s.append(np.where(ok, (sa - sb >= rand) & (sa > np.maximum(sb, 0) * rel), np.nan))
        idle.append(np.where(ok, active[:, a].sum(1) == 0, np.nan))
        ratio.append(np.where(ok, np.log((fa + 50) / (fb + 50)), np.nan))
    with np.errstate(invalid='ignore'):
        return pd.DataFrame({
            'hr_fuel_growth_rate': np.nanmean(grow_f, 0), 'hr_fuel_drop_rate': np.nanmean(drop_f, 0),
            'hr_store_growth_rate': np.nanmean(grow_s, 0), 'hr_idle_quarter_rate': np.nanmean(idle, 0),
            'hr_fuel_qoq_std': np.nanstd(ratio, 0), 'hr_fuel_qoq_mean': np.nanmean(ratio, 0),
            'hr_n_quarters': np.sum(~np.isnan(ratio), 0)}, index=ids)


def extra_features(d, h, t, ids, config):
    """The bg_, hr_ and tm_ groups. The CLV regressors use them; the Opportunity classifier does not."""
    baskets = h.groupby('TransactionId').agg(ID=('ID', 'first'), age=('age', 'min'), time=('_time', 'first'))
    fuel_baskets = h[h.is_fuel].groupby('TransactionId').agg(ID=('ID', 'first'), age=('age', 'min'),
                                                             rand=('amt', 'sum'))
    store_baskets = h[h.nonfuel & h.qualifying].groupby('TransactionId').agg(
        ID=('ID', 'first'), age=('age', 'min'), rand=('amt', 'sum'))

    # Timing, over the last year of visits
    year = baskets[baskets.age < 365]
    hour, weekday, day = year.time.dt.hour, year.time.dt.dayofweek, year.time.dt.day
    timing = pd.DataFrame({
        'tm_morning_share': hour.between(5, 8).groupby(year.ID).mean(),
        'tm_midday_share': hour.between(9, 14).groupby(year.ID).mean(),
        'tm_evening_share': hour.between(15, 18).groupby(year.ID).mean(),
        'tm_weekend_share': (weekday >= 5).groupby(year.ID).mean(),
        'tm_payday_share': ((day >= 25) | (day <= 2)).groupby(year.ID).mean(),
        'tm_hour_std': hour.groupby(year.ID).std(),
        'tm_top_weekday_share': weekday.groupby(year.ID).agg(lambda s: s.value_counts(normalize=True).iloc[0]),
    }).reindex(ids)

    return pd.concat([customer_value_features(baskets, ids, 'bg_all'),
                      customer_value_features(fuel_baskets, ids, 'bg_fuel', 'rand'),
                      customer_value_features(store_baskets, ids, 'bg_store', 'rand'),
                      past_growth_features(h, t, ids, d._time.min(), config),
                      timing], axis=1)
