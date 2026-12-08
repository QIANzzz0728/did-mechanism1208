import pandas as pd, numpy as np, os
from linearmodels.panel import PanelOLS
import warnings
warnings.filterwarnings('ignore')

P = r'D:\cxdownload\跨境电商综试区\合并_公司年度_DID.dta'
OUT = r'D:\cxdownload\机制分析'
os.makedirs(OUT, exist_ok=True)

d = pd.read_stata(P, convert_categoricals=False)
d['ln营收'] = np.log(d['营业总收入'].where(d['营业总收入'] > 0))

# ---------- 机制变量构造 ----------
d['lnEmploy'] = np.log(d['Employ'].where(d['Employ'] > 0))
d['Cashflow_c'] = d['Cashflow']          # 经营现金流/总资产，与营收无同源关系

def wins(s, lo=1, hi=99):
    a, b = np.nanpercentile(s, [lo, hi]); return s.clip(a, b)

for c in ['lnEmploy','Cashflow_c','Mfee']:
    d[c] = wins(d[c])

# 事前值（2014 年及以前，综试区首批 2015-03 批复前）
for c, pre in [('lnEmploy','lnEmploy_pre'), ('Cashflow_c','Cashflow_pre')]:
    d[pre] = d.groupby('证券代码')[c].transform(
        lambda s: np.nanmean(s[d.loc[s.index,'year'] <= 2014]) if (d.loc[s.index,'year'] <= 2014).any() else np.nan)

# 当期变量中心化（用于调节效应，避免与主效应共线）
for c in ['lnEmploy','Cashflow_c']:
    d[c+'_c'] = d[c] - d[c].mean()
    d['did_x_'+c] = d['did'] * d[c+'_c']

CTRL = ['Size','Lev','ROA','Growth','Cashflow','Top1','SOE','Dual','Big4','ListAge']

def fit(yv, xv, data, cluster='city'):
    xs = [x for x in xv if x != yv]
    df = data.dropna(subset=[yv]+xs).copy()
    if len(df) < 500: return None
    s = df.set_index(['证券代码','year'])
    m = PanelOLS(s[yv], s[xs], entity_effects=True, time_effects=True,
                 drop_absorbed=True, check_rank=False)
    if cluster == 'city':
        return m.fit(cov_type='clustered', clusters=s['所属城市'])
    return m.fit(cov_type='clustered', cluster_entity=True)

def show(tag, r, keys=None):
    if r is None:
        print(f'{tag}: 无法估计'); return
    print(f'\n--- {tag} ---  N={int(r.nobs)}  R2(within)={r.rsquared_within:.4f}')
    for k in (keys or r.params.index):
        if k in r.params.index:
            b,t,p = r.params[k], r.tstats[k], r.pvalues[k]
            star = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
            print(f'  {k:22s} {b:11.4f}  t={t:6.2f}  p={p:.3f} {star}')

res = []

# ========== 检验一：did -> 机制变量 ==========
print('='*66)
print('检验一　政策是否驱动了机制变量（被解释变量换成 M）')
print('='*66)

specs = [
    ('lnEmploy', '就业规模 ln(员工数)'),
    ('Cashflow_c', '经营性现金流/总资产'),
    ('Mfee', '管理费用率（对照，预期不显著）'),
]
for v, name in specs:
    # 第1列：仅 did + FE
    r1 = fit(v, ['did'], d)
    # 第2列：+ 财务控制（剔除自身）
    c2 = [c for c in ['Size','Lev','ROA','Growth','Top1'] if c != v]
    r2 = fit(v, ['did']+c2, d)
    # 第3列：+ 治理控制
    c3 = [c for c in CTRL if c != v]
    r3 = fit(v, ['did']+c3, d)
    print(f'\n### {name}  ({v})')
    for lab, r in [('(1) 仅FE', r1), ('(2) +财务', r2), ('(3) +治理', r3)]:
        if r is None: print(f'  {lab}: NA'); continue
        b,t,p = r.params['did'], r.tstats['did'], r.pvalues['did']
        star = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
        print(f'  {lab:12s} did={b:10.4f} t={t:6.2f} p={p:.3f}{star:3s} N={int(r.nobs)}')
        res.append(dict(检验='X→M', 机制变量=v, 规格=lab, 系数=b, t值=t, p值=p, N=int(r.nobs)))

# ========== 检验二：调节效应（调节变量由 x 驱动）==========
print('\n'+'='*66)
print('检验二　调节效应：Y 对 did 与 did×M 回归')
print('='*66)

for mv, name in [('lnEmploy','就业规模'), ('Cashflow_c','经营现金流')]:
    xv = ['did', 'did_x_'+mv, mv+'_c'] + [c for c in CTRL if c not in (mv, 'Cashflow')]
    if mv == 'Cashflow_c':
        xv = ['did', 'did_x_'+mv, mv+'_c'] + [c for c in CTRL if c != 'Cashflow']
    r = fit('ln营收', xv, d)
    print(f'\n### 调节变量 = 当期{name}（中心化）')
    show(f'ln营收 ~ did + did×{mv} + {mv}', r,
         keys=['did','did_x_'+mv, mv+'_c'])
    if r is not None:
        for k in ['did','did_x_'+mv]:
            res.append(dict(检验='调节效应', 机制变量=mv, 规格=k, 系数=r.params[k],
                            t值=r.tstats[k], p值=r.pvalues[k], N=int(r.nobs)))

# ========== 检验三：事前调节（外生，避免 M 内生）==========
print('\n'+'='*66)
print('检验三　事前调节：did × 政策前(≤2014)M 高低分组')
print('='*66)

for pre, mv, name in [('lnEmploy_pre','lnEmploy','就业规模'), ('Cashflow_pre','Cashflow_c','经营现金流')]:
    med = d[pre].median()
    d['High_'+mv] = (d[pre] > med).astype(float)
    d.loc[d[pre].isna(), 'High_'+mv] = np.nan
    d['did_x_High_'+mv] = d['did'] * d['High_'+mv]
    xv = ['did','did_x_High_'+mv] + [c for c in CTRL if c != mv]
    r = fit('ln营收', xv, d)
    n_hi = d.loc[d['High_'+mv]==1,'证券代码'].nunique()
    n_lo = d.loc[d['High_'+mv]==0,'证券代码'].nunique()
    print(f'\n### 事前{name} 高/低（中位数 {med:.4f}；高 {n_hi} 家 / 低 {n_lo} 家）')
    show(f'ln营收 ~ did + did×事前{name}高', r, keys=['did','did_x_High_'+mv])
    if r is not None:
        b1 = r.params['did']; b2 = r.params['did_x_High_'+mv]
        print(f'  → 低组效应 = {b1:+.4f} ({100*(np.exp(b1)-1):+.2f}%)')
        print(f'  → 高组效应 = {b1+b2:+.4f} ({100*(np.exp(b1+b2)-1):+.2f}%)')
        for k in ['did','did_x_High_'+mv]:
            res.append(dict(检验='事前调节', 机制变量=mv, 规格=k, 系数=r.params[k],
                            t值=r.tstats[k], p值=r.pvalues[k], N=int(r.nobs)))

pd.DataFrame(res).to_csv(os.path.join(OUT,'机制回归结果.csv'), index=False, encoding='utf-8-sig')
d[['证券代码','year','ln营收','did','lnEmploy','Cashflow_c','lnEmploy_pre','Cashflow_pre',
   'did_x_lnEmploy','did_x_Cashflow_c']].to_csv(
    os.path.join(OUT,'机制分析_数据切片.csv'), index=False, encoding='utf-8-sig')
print('\n结果已保存')
