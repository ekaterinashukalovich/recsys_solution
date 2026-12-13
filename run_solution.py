"""Запуск: python run_solution.py --data DIR_WITH_PARQUET --out OUT_DIR
Обучение на псевдо-отсечениях, проверка качества и создание двух CSV-файлов.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from recsys import *

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', default='out')
ap.add_argument('--cutoffs', type=int, nargs='+', default=[24, 48, 72, 96, 120])
ap.add_argument('--max-train-req', type=int, default=150_000)
ap.add_argument('--neg-frac', type=float, default=0.3)
ap.add_argument('--trees', type=int, default=400)
ap.add_argument('--chunk', type=int, default=20_000)
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
t0 = time.time()
log = lambda *x: print(f'[{time.time()-t0:6.0f}s]', *x, flush=True)


def read_parquet(name, columns=None):
    return pd.read_parquet(os.path.join(a.data, name + '.parquet'), columns=columns)


cat = Catalog(read_parquet('catalog'))
log('catalog', len(cat.item))


def read_history():
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(
            os.path.join(a.data, 'history.parquet'),
            columns=['user_id', 'item_id', 'event_type', 'event_time_offset_us'],
            read_dictionary=['event_type']
        )
        return table.to_pandas()
    except ImportError:
        return read_parquet(
            'history',
            ['user_id', 'item_id', 'event_type', 'event_time_offset_us']
        )


E_all = prep_events(read_history())
log('history', len(E_all))

CACHE_VERSION = 'v2'
KEEP = FEATS + ['request_id', 'ri', 'item_id', 'y', 'nrel', 'Tc']
sets = {}

for h in a.cutoffs:
    Tc = -h * US
    cache = os.path.join(
        a.out,
        f'{CACHE_VERSION}_cache_cut{h}_n{a.max_train_req}_neg{a.neg_frac}.pkl'
    )

    if os.path.exists(cache):
        sets[h] = pd.read_pickle(cache)
        log(
            f'cutoff {h}h: загружено из кэша {cache}, '
            f'строк {len(sets[h])}'
        )
        continue

    R = pseudo_requests(E_all[E_all.t <= Tc], Tc, a.max_train_req, seed=h)
    F = build_features(E_all, cat, R, Tc, labels=True)

    # Сохраняем все запросы с позитивами и небольшую долю запросов без них.
    pos = (F.groupby('ri').nrel.transform('max') > 0).values
    neg_ri = F.loc[~pos, 'ri'].unique()
    keep_neg = (
        set(np.random.default_rng(h).choice(
            neg_ri,
            int(len(neg_ri) * a.neg_frac),
            replace=False
        ))
        if len(neg_ri) else set()
    )

    npos = int(F.y.sum())
    nrows = len(F)
    F = F.loc[pos | F.ri.isin(keep_neg).values, KEEP].copy()

    for col in FEATS:
        if F[col].dtype == np.float64:
            F[col] = F[col].astype(np.float32)

    F.to_pickle(cache)
    sets[h] = F
    log(
        f'cutoff {h}h: requests={len(R)} cand_rows={nrows} '
        f'positives={npos} (сохранено в {cache})'
    )

val_h = min(a.cutoffs)
train_parts = [
    sets[h].assign(Tc=-h * US)
    for h in a.cutoffs if h != val_h
]
tr = pd.concat(train_parts, ignore_index=True)
tr = tr.sort_values(['Tc', 'ri'], kind='stable')

model, pred = fit_ranker(
    to_matrix(tr),
    tr.y.values,
    group_sizes(tr),
    a.trees
)

Fv = sets[val_h]
Fv = Fv[Fv.nrel > 0].sort_values(['Tc', 'ri'], kind='stable')

metrics = {
    'baseline_v24': evaluate(
        Fv, Fv.v24.values + 1e-6 * np.random.rand(len(Fv)), False
    ),
    'baseline_cov_norm': evaluate(
        Fv, Fv.cov_norm.values + 1e-4 * Fv.v24.values, False
    ),
    'ranker': evaluate(
        Fv, pred(model, to_matrix(Fv)), False
    )
}
log(
    'validation (псевдо-отсечение -%dh):' % val_h,
    json.dumps(metrics, indent=1)
)
with open(os.path.join(a.out, 'metrics.json'), 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=1, ensure_ascii=False)

del tr, Fv

train_parts = [
    sets[h].assign(Tc=-h * US)
    for h in a.cutoffs
]
tr = pd.concat(train_parts, ignore_index=True)
tr = tr.sort_values(['Tc', 'ri'], kind='stable')

model, pred = fit_ranker(
    to_matrix(tr),
    tr.y.values,
    group_sizes(tr),
    a.trees
)
del sets
log('final model fitted')


def predict_requests(name, outname):
    Rq = read_parquet(name).rename(
        columns={'anchor_view_offset_us': 't'}
    )
    result_parts = []

    for start in range(0, len(Rq), a.chunk):
        part = Rq.iloc[start:start + a.chunk].copy()

        # ri создаётся заново внутри каждого чанка; request_id остаётся исходным.
        F = build_features(E_all, cat, part, 0, labels=False)
        scores = pred(model, to_matrix(F))
        result_parts.append(top10_strings(F, scores))

        log(f'{name}: {min(start + a.chunk, len(Rq))}/{len(Rq)}')

    recommendations = pd.concat(result_parts).rename('item_ids').reset_index()
    out = Rq[['request_id']].merge(
        recommendations,
        on='request_id',
        how='left',
        validate='one_to_one'
    )
    out['item_ids'] = out['item_ids'].fillna('').astype(str)

    if out.request_id.duplicated().any():
        raise ValueError(f'{name}: обнаружены повторяющиеся request_id')
    if len(out) != len(Rq):
        raise ValueError(f'{name}: число строк ответа не совпадает с числом запросов')

    path = os.path.join(a.out, outname)
    out.to_csv(path, index=False, encoding='utf-8')
    log(
        outname,
        len(out),
        'rows; empty:',
        int((out.item_ids.str.strip() == '').sum()),
        'bytes:',
        os.path.getsize(path)
    )


predict_requests('requests', 'answer.csv')
predict_requests('requests_extra', 'answer_extra.csv')
