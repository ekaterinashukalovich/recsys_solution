"""i2i-рексистема для объявлений: кандидаты (4 источника) + ранжирование градиентным бустингом.

Все признаки считаются только по событиям с t <= Tc (момент отсечения запроса), поэтому
код одинаково работает на обучении (псевдо-отсечения внутри истории) и в проде (Tc = 0).
"""
import numpy as np, pandas as pd

US = 3_600_000_000        
NULL32 = np.iinfo(np.int32).min
WIN = (1, 6, 24, 72, 168, None)         
ET = {'view': 0, 'favorite': 1, 'first_text_message': 2}


def mkkey(mc, rg):
    return (np.asarray(mc).astype(np.int64) << 32) | (np.asarray(rg).astype(np.int64) & 0xffffffff)


# ----------------------------------------------------------------- каталог
class Catalog:
    """Каталог, отсортированный по (microcat, region, location): пул кандидатов = непрерывный срез."""
    def __init__(self, df):
        fix = lambda col: df[col].fillna(NULL32).astype(np.int32).values 
        mc, rg, lc, it = fix('microcat_id'), fix('region_id'), fix('location_id'), fix('item_id')
        key = mkkey(mc, rg)
        order = np.lexsort((lc, key))
        self.item = it[order]
        self.key = key[order]
        self.loc = lc[order]
        self.mc = mc[order]
        self.index = pd.Index(self.item)
        self.ukey, self.kstart = np.unique(self.key, return_index=True)
        self.kend = np.append(self.kstart[1:], len(self.item))
        self.umc, self.mcstart = np.unique(self.mc, return_index=True)
        self.mcend = np.append(self.mcstart[1:], len(self.item))
        self._mc_to_bounds = {
            int(k): (int(a), int(b))
            for k, a, b in zip(self.umc, self.mcstart, self.mcend)
        }
        self._key_to_bounds = {
            int(k): (int(a), int(b))
            for k, a, b in zip(self.ukey, self.kstart, self.kend)
        }

    def rows(self, items):
        return self.index.get_indexer(items)

    def slice(self, key):
        bounds = self._key_to_bounds.get(int(key))
        return bounds if bounds is not None else (0, 0)

    def microcat_slice(self, microcat):
        return self._mc_to_bounds.get(int(microcat), (0, 0))


# ------------------------------------------------------- статистики объектов
def _et_codes(et):
    et = pd.Series(et)
    if isinstance(et.dtype, pd.CategoricalDtype):    
        lut = np.array([ET[c] for c in et.cat.categories], dtype=np.int8)
        return lut[et.cat.codes.values]
    return et.map(ET).values.astype(np.int8)


def prep_events(H):
    """H: DataFrame user_id,item_id,event_type,event_time_offset_us -> компактный вид."""
    return pd.DataFrame({
        'user_id': H.user_id.values.astype(np.int32),
        'item_id': H.item_id.values.astype(np.int32),
        'et': _et_codes(H.event_type),
        't': H.event_time_offset_us.values.astype(np.int64)})


def item_stats(E, Tc):
    """Счётчики событий по окнам. E уже отфильтрован t <= Tc. Возвращает DataFrame индекс=item_id."""
    codes, uniq = pd.factorize(E.item_id.values)
    n = len(uniq)
    hrs = (Tc - E.t.values) / US
    out = {}
    for et, nm in ((0, 'v'), (1, 'f'), (2, 'm')):
        me = E.et.values == et
        for w in WIN:
            m = me if w is None else me & (hrs < w)
            out[f'{nm}{"all" if w is None else w}'] = np.bincount(codes[m], minlength=n).astype(np.float32)
    s = pd.Series(hrs)
    g = s.groupby(codes)
    out['age_h'] = g.max().values.astype(np.float32)   
    out['last_h'] = g.min().values.astype(np.float32)  
    return pd.DataFrame(out, index=uniq)


def user_item_table(E, users, Tc):
    """По (user,item): n просмотров/избранного, давность последнего контакта, писал ли продавцу."""
    Eu = E[E.user_id.isin(users)]
    hrs = (Tc - Eu.t.values) / US
    d = pd.DataFrame({'user_id': Eu.user_id.values, 'item_id': Eu.item_id.values,
                      'nv': (Eu.et.values == 0).astype(np.int16), 'nf': (Eu.et.values == 1).astype(np.int16),
                      'msg': (Eu.et.values == 2).astype(np.int8), 'h': hrs.astype(np.float32)})
    g = d.groupby(['user_id', 'item_id'], sort=False)
    ui = g.agg(u_nv=('nv', 'sum'), u_nf=('nf', 'sum'), u_msg=('msg', 'max'), u_last_h=('h', 'min')).reset_index()
    us = d.groupby('user_id').agg(us_n=('nv', 'size'), us_msg=('msg', 'sum'))
    us['us_n24'] = d[d.h < 24].groupby('user_id').size().reindex(us.index).fillna(0)
    return ui, us.reset_index()


# --------------------------------------------------------- кандидаты
def pop_score(ist):
    return (ist.v24 + 0.3 * ist.v72 / 3 + 3 * ist.f24 + 10 * ist.m24).astype(np.float32)


def topk_by_group(cat, score_cat, groups_start, groups_end, group_ids, K):
    """Для каждой группы (срез каталога) берёт top-K по score. Возвращает DataFrame(group, item)."""
    gs, its = [], []
    for g, a, b in zip(group_ids, groups_start, groups_end):
        s = score_cat[a:b]
        if b - a > K:
            idx = np.argpartition(-s, K)[:K]
        else:
            idx = np.arange(b - a)
        idx = idx[np.argsort(-s[idx], kind='stable')]
        gs.append(np.full(len(idx), g)); its.append(cat.item[a:b][idx])
    if not gs:
        return pd.DataFrame({'g': np.zeros(0, np.int64), 'item_id': np.zeros(0, np.int32)})
    return pd.DataFrame({'g': np.concatenate(gs), 'item_id': np.concatenate(its)})


def coview(E, Tc, anchors, cat, days=7, max_viewers=60, per_user=40):
    """Совместные просмотры: для якорей a -> объекты, которые смотрели те же пользователи (в том же key)."""
    hrs = (Tc - E.t.values) / US
    m = (E.et.values <= 1) & (hrs < days * 24)
    V = pd.DataFrame({'user_id': E.user_id.values[m], 'item_id': E.item_id.values[m], 'h': hrs[m].astype(np.float32)})
    V = V.groupby(['user_id', 'item_id'], sort=False).h.min().reset_index()
    VA = V[V.item_id.isin(anchors)].sort_values('h')
    VA = VA.groupby('item_id', sort=False).head(max_viewers)[['item_id', 'user_id']].rename(columns={'item_id': 'anchor_item_id', 'user_id': 'viewer'})
    nview = VA.groupby('anchor_item_id').size().rename('a_viewers')
    # объекты зрителей: последние per_user
    vs = VA.viewer.unique()
    VU = V[V.user_id.isin(vs)].sort_values('h').groupby('user_id', sort=False).head(per_user)
    VU = VU.rename(columns={'user_id': 'viewer'})[['viewer', 'item_id']]
    j = VA.merge(VU, on='viewer')
    j = j[j.item_id != j.anchor_item_id]
    cov = j.groupby(['anchor_item_id', 'item_id']).size().rename('cov').reset_index()
    return cov, nview


def make_candidates(R, E, ist, cat, Tc, ui, K_pop=60, K_loc=25, K_cov=50, K_seen=40,
                    K_mc=60, K_global=20):
    """R: DataFrame request_id,user_id,anchor_item_id,t (t в мкс). Возвращает DataFrame (ri, item_id, src_*)."""
    R = R.reset_index(drop=True)
    ar = cat.rows(R.anchor_item_id.values)
    ok = ar >= 0
    R = R[ok].reset_index(drop=True); ar = ar[ok]
    R['akey'] = cat.key[ar]; R['aloc'] = cat.loc[ar]
    R['amc'] = cat.mc[ar]
    R['ri'] = np.arange(len(R))

    ps = pop_score(ist)
    score_cat = ps.reindex(cat.item).fillna(0).values.astype(np.float32)

    uk = np.unique(R.akey.values)
    sl = np.array([cat.slice(k) for k in uk]).reshape(-1, 2)
    top = topk_by_group(cat, score_cat, sl[:, 0], sl[:, 1], uk, K_pop)
    c_pop = R[['ri', 'akey']].merge(top, left_on='akey', right_on='g')[['ri', 'item_id']].assign(s_pop=1)

    # Дополнительный пул по микрокатегории: не отсекаем объявления из других регионов.
    mc_groups = np.unique(R.amc.values)
    mc_bounds = np.array([cat.microcat_slice(k) for k in mc_groups], dtype=np.int64)
    top_mc = topk_by_group(
        cat, score_cat, mc_bounds[:, 0], mc_bounds[:, 1], mc_groups, K_mc
    )
    c_mc = (
        R[['ri', 'amc']].merge(top_mc, left_on='amc', right_on='g')
        [['ri', 'item_id']].assign(s_mc=1)
    )

    # Общепопулярный резерв нужен для микрокатегорий с маленьким каталогом.
    if len(score_cat) > K_global:
        global_idx = np.argpartition(-score_cat, K_global)[:K_global]
    else:
        global_idx = np.arange(len(score_cat))
    global_idx = global_idx[np.argsort(-score_cat[global_idx], kind='stable')]
    global_items = cat.item[global_idx]
    c_global = R[['ri']].merge(
        pd.DataFrame({'item_id': global_items}), how='cross'
    )[['ri', 'item_id']].assign(s_global=1)

    kl = R[['akey', 'aloc']].drop_duplicates()
    rows = []
    for k, l in zip(kl.akey.values, kl.aloc.values):
        a, b = cat.slice(k)
        seg = cat.loc[a:b]
        lo = a + np.searchsorted(seg, l, 'left'); hi = a + np.searchsorted(seg, l, 'right')
        rows.append((k, l, lo, hi))
    kl_ = pd.DataFrame(rows, columns=['akey', 'aloc', 'lo', 'hi'])
    topl = topk_by_group(cat, score_cat, kl_.lo.values, kl_.hi.values, np.arange(len(kl_)), K_loc)
    kl_['g'] = np.arange(len(kl_))
    c_loc = R[['ri', 'akey', 'aloc']].merge(kl_[['akey', 'aloc', 'g']], on=['akey', 'aloc']).merge(topl, on='g')[['ri', 'item_id']].assign(s_loc=1)

    uu = ui[ui.u_msg == 0][['user_id', 'item_id', 'u_last_h']]
    j = R[['ri', 'user_id', 'akey']].merge(uu, on='user_id')
    rr = cat.rows(j.item_id.values)
    good = rr >= 0
    j = j[good]; rr = rr[good]
    j = j[cat.key[rr] == j.akey.values]
    c_seen = j.sort_values('u_last_h').groupby('ri', sort=False).head(K_seen)[['ri', 'item_id']].assign(s_seen=1)

    cov, nview = coview(E, Tc, set(R.anchor_item_id.values), cat)
    j = R[['ri', 'anchor_item_id', 'amc', 'user_id']].merge(cov, on='anchor_item_id')
    rr = cat.rows(j.item_id.values); good = rr >= 0
    j = j[good]; rr = rr[good]
    j = j[cat.mc[rr] == j.amc.values]
    j = j.sort_values(['ri', 'cov'], ascending=[True, False]).groupby('ri', sort=False).head(K_cov)
    c_cov = j[['ri', 'item_id', 'cov']].assign(s_cov=1)

    cand = c_pop
    for c in (c_mc, c_global, c_loc, c_seen, c_cov):
        cand = cand.merge(c, on=['ri', 'item_id'], how='outer')
    for s in ('s_pop', 's_mc', 's_global', 's_loc', 's_seen', 's_cov'):
        cand[s] = cand[s].fillna(0).astype(np.int8)
    if 'cov' in cand.columns:
        cand = cand.drop(columns='cov')
    cand = cand.merge(R[['ri', 'user_id', 'anchor_item_id', 'amc']], on='ri')
    cand = cand[cand.item_id != cand.anchor_item_id]
    msg = ui[ui.u_msg > 0][['user_id', 'item_id']].assign(_m=1)
    cand = cand.merge(msg, on=['user_id', 'item_id'], how='left')
    cand = cand[cand._m.isna()].drop(columns='_m')

    # Резервное дополнение: не оставляем запрос без рекомендаций из-за узкого пула.
    counts = cand.groupby('ri').size()
    short_ri = R.loc[
        R.ri.map(counts).fillna(0).values < 10, 'ri'
    ].tolist()
    if short_ri:
        fallback_order = np.argsort(-score_cat, kind='stable')[:5000]
        fallback_items = cat.item[fallback_order]
        msg_by_user = (
            ui[ui.u_msg > 0].groupby('user_id').item_id.apply(set).to_dict()
        )
        existing_by_ri = cand.groupby('ri').item_id.apply(set).to_dict()
        rows = []
        req_by_ri = R.set_index('ri')
        for ri in short_ri:
            req = req_by_ri.loc[ri]
            already = existing_by_ri.get(ri, set())
            blocked = msg_by_user.get(req.user_id, set())
            added = 0
            for item in fallback_items:
                if item == req.anchor_item_id or item in already or item in blocked:
                    continue
                rows.append({
                    'ri': ri, 'item_id': int(item),
                    's_pop': 0, 's_mc': 0, 's_global': 1,
                    's_loc': 0, 's_seen': 0, 's_cov': 0,
                    'user_id': req.user_id,
                    'anchor_item_id': req.anchor_item_id,
                    'amc': req.amc
                })
                already.add(item)
                added += 1
                if len(already) >= 10:
                    break
        if rows:
            cand = pd.concat([cand, pd.DataFrame(rows)], ignore_index=True)

    return R, cand, cov, nview


# ------------------------------------------------------------ признаки
def add_features(R, cand, ist, ui, us, cov, nview, cat, Tc):
    c = cand
    c = c.merge(ist.reset_index().rename(columns={'index': 'item_id'}), on='item_id', how='left')
    ia = ist.add_prefix('a_')[['a_v24', 'a_v6', 'a_m24', 'a_m168', 'a_f24', 'a_vall', 'a_age_h', 'a_last_h']]
    c = c.merge(R[['ri', 'akey', 'aloc', 't']].assign(req_age_h=(Tc - R.t.values) / US), on='ri')
    c = c.merge(R[['ri', 'anchor_item_id']], on='ri', suffixes=('', '_r'))
    c = c.merge(ia.reset_index().rename(columns={'index': 'anchor_item_id'}), on='anchor_item_id', how='left')
    c = c.merge(ui[['user_id', 'item_id', 'u_nv', 'u_nf', 'u_last_h']], on=['user_id', 'item_id'], how='left')
    c = c.merge(us, on='user_id', how='left')
    c = c.merge(cov.rename(columns={'cov': 'cov'}), on=['anchor_item_id', 'item_id'], how='left')
    c = c.merge(nview.reset_index(), on='anchor_item_id', how='left')
    rr = cat.rows(c.item_id.values)
    c['same_microcat'] = (cat.mc[rr] == c.amc.values).astype(np.int8)
    c['same_region'] = (cat.key[rr] == c.akey.values).astype(np.int8)
    c['same_loc'] = (cat.loc[rr] == c.aloc.values).astype(np.int8)
    kk = np.unique(c.akey.values)
    sizes = {k: (lambda ab: ab[1] - ab[0])(cat.slice(k)) for k in kk}
    c['pool_size'] = c.akey.map(sizes).astype(np.float32)
    c['cov'] = c['cov'].fillna(0); c['a_viewers'] = c['a_viewers'].fillna(0)
    c['cov_norm'] = c['cov'] / np.sqrt(c['a_viewers'] + 1) / np.sqrt(c['v168'].fillna(0) + 1)
    c['v24_rel'] = c.v24 / (c.a_v24 + 1)
    c['v24_over_all'] = c.v24 / (c.vall + 1)
    c['v6_over_24'] = c.v6 / (c.v24 + 1)
    c['m_over_v'] = (c.m168 + 0.1) / (c.v168 + 1)
    c['dloc'] = c.same_loc
    for col in ('u_nv', 'u_nf', 'u_last_h'):
        c[col] = c[col].astype(np.float32)
    return c


FEATS = ['s_pop', 's_mc', 's_global', 's_loc', 's_seen', 's_cov',
         'v1', 'v6', 'v24', 'v72', 'v168', 'vall', 'f24', 'f168', 'fall', 'm24', 'm168', 'mall', 'age_h', 'last_h',
         'a_v24', 'a_v6', 'a_m24', 'a_m168', 'a_f24', 'a_vall', 'a_age_h', 'a_last_h', 'req_age_h',
         'u_nv', 'u_nf', 'u_last_h', 'us_n', 'us_msg', 'us_n24',
         'cov', 'a_viewers', 'cov_norm', 'same_microcat', 'same_region', 'same_loc',
         'pool_size', 'v24_rel', 'v24_over_all', 'v6_over_24', 'm_over_v']


# ---------------------------------------------------------- метрики
def ndcg10(ranked, relset):
    dcg = sum(1 / np.log2(i + 2) for i, x in enumerate(ranked[:10]) if x in relset)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(10, len(relset))))
    return dcg / idcg if idcg else 0.0


# ------------------------------------------------- сборка обучающих/боевых наборов
def pseudo_requests(E, Tc, max_req=None, seed=0):
    """Имитация боевых запросов: просмотры пользователя в (Tc-6ч, Tc] -> (user, anchor)."""
    m = (E.et.values == 0) & (E.t.values > Tc - 6 * US) & (E.t.values <= Tc)
    W = E[m].groupby(['user_id', 'item_id']).t.max().reset_index().rename(columns={'item_id': 'anchor_item_id'})
    if max_req and len(W) > max_req:
        W = W.sample(max_req, random_state=seed)
    W['request_id'] = np.arange(len(W))
    return W.reset_index(drop=True)


def build_features(E_all, cat, R, Tc, labels=True, **kw):
    """Признаки по кандидатам для запросов R на момент Tc. Только события t<=Tc (без утечек)."""
    E = E_all[E_all.t <= Tc]
    ist = item_stats(E, Tc)
    ui, us = user_item_table(E, set(R.user_id.unique()), Tc)
    R, cand, cov, nview = make_candidates(R, E, ist, cat, Tc, ui, **kw)
    F = add_features(R, cand, ist, ui, us, cov, nview, cat, Tc)
    F['Tc'] = Tc
    F = F.merge(R[['ri', 'request_id']], on='ri')
    if labels:
        A = E_all[(E_all.et == 2) & (E_all.t > Tc) & (E_all.t <= Tc + 24 * US)][
            ['user_id', 'item_id']
        ].drop_duplicates()
        rr = cat.rows(A.item_id.values)
        A = A.loc[rr >= 0].copy()
        T = R[['ri', 'user_id', 'anchor_item_id']].merge(A, on='user_id')
        # Метки не ограничиваем микрокатегорией или регионом: это не должно
        # искусственно завышать полноту кандидатного набора.
        T = T[T.item_id != T.anchor_item_id]
        T = T.merge(ui[ui.u_msg > 0][['user_id', 'item_id']].assign(_m=1), on=['user_id', 'item_id'], how='left')
        T = T[T._m.isna()]
        nrel = T.groupby('ri').size().rename('nrel').reset_index()
        T = T.assign(y=1)
        F = F.merge(T[['ri', 'item_id', 'y']], on=['ri', 'item_id'], how='left')
        F['y'] = F.y.fillna(0).astype(np.int8)
        F = F.merge(nrel, on='ri', how='left'); F['nrel'] = F.nrel.fillna(0)
    return F


def evaluate(F, score, verbose=True, name=''):
    """NDCG@10 и Recall@100 по запросам, у которых есть релевантные (IDCG берётся по полному R_q)."""
    G = F.assign(sc=score).sort_values(['Tc', 'ri', 'sc'], ascending=[True, True, False])
    g = G.groupby(['Tc', 'ri'], sort=False)
    top = g.head(10)
    disc = 1 / np.log2(top.groupby(['Tc', 'ri'], sort=False).cumcount().values + 2)
    dcg = pd.Series(disc * top.y.values).groupby([top.Tc.values, top.ri.values]).sum()
    nrel = G.groupby(['Tc', 'ri']).nrel.first()
    nrel = nrel[nrel > 0]
    idcg = nrel.apply(lambda n: sum(1 / np.log2(i + 2) for i in range(min(10, int(n)))))
    nd = dcg.reindex(idcg.index).fillna(0) / idcg
    t100 = g.head(100)
    rec = t100.groupby(['Tc', 'ri']).y.sum().reindex(nrel.index).fillna(0) / nrel
    full = G.groupby(['Tc', 'ri']).y.sum().reindex(nrel.index).fillna(0) / nrel
    out = dict(ndcg10=float(nd.mean()), recall100=float(rec.mean()), recall_candset=float(full.mean()),
               mean_cands=float(G.groupby(['Tc', 'ri']).size().mean()), n_requests=int(len(nrel)))
    if verbose:
        print(name, out)
    return out


# ------------------------------------------------------------------ модель
def fit_ranker(X, y, groups=None, n_estimators=400):
    """LightGBM lambdarank если установлен, иначе sklearn HistGradientBoosting."""
    try:
        import lightgbm as lgb
        lgb.LGBMRanker()          # проверка, что библиотека реально загружается (на Mac нужен libomp)
        print('ranker: LightGBM lambdarank', flush=True)
        m = lgb.LGBMRanker(objective='lambdarank', n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                           min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           lambdarank_truncation_level=20, verbose=-1)
        m.fit(X, y, group=groups)
        return m, lambda mm, Z: mm.predict(Z)
    except Exception as e:
        print('ranker: LightGBM недоступен (%s) -> sklearn HistGradientBoosting' % type(e).__name__, flush=True)
        from sklearn.ensemble import HistGradientBoostingClassifier
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=n_estimators, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        m.fit(X, y)
        return m, lambda mm, Z: mm.predict_proba(Z)[:, 1]


def group_sizes(F):
    return F.groupby(['Tc', 'ri'], sort=False).size().values


def to_matrix(F):
    return F[FEATS].fillna(-1).values.astype(np.float32)


def top10_strings(F, score):
    G = F[['request_id', 'item_id']].assign(sc=score)
    G = G.sort_values(
        ['request_id', 'sc', 'item_id'],
        ascending=[True, False, True],
        kind='stable'
    )
    G = G.groupby('request_id', sort=False).head(10)
    return G.groupby('request_id', sort=False).item_id.apply(
        lambda s: ' '.join(map(str, s.tolist()))
    )
