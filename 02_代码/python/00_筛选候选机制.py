import pandas as pd, numpy as np
from pandas.api.types import is_numeric_dtype
from linearmodels.panel import PanelOLS

P = r'D:\cxdownload\跨境电商综试区\合并_公司年度_DID.dta'
d = pd.read_stata(P, convert_categoricals=False)
d['ln营收'] = np.log(d['营业总收入'].where(d['营业总收入'] > 0))

CAND = ['ATO','Mfee','Cashflow','Lev','TobinQ','Growth','INV','FIXED','Cap2',
        '供应链家数','平均空间距离','同省比例','客户家数','客户集中度','供应链集中度',
        'Occupy','Employ','Pay','INST','Top1']

def wins(s, lo=1, hi=99):
    a, b = np.nanpercentile(s, [lo, hi]); return s.clip(a, b)

for c in CAND:
    d[c+'_w'] = wins(d[c])

CTRL = ['Size','Lev','ROA','Growth','Cashflow','Top1','SOE','Dual','Big4','ListAge']

def run(yvar, data, ctrl=CTRL, cluster='city'):
    xs = [c for c in ctrl if c != yvar]
    df = data.dropna(subset=[yvar, 'did'] + xs).copy()
    if len(df) < 500:
        return None
    s = df.set_index(['证券代码','year'])
    m = PanelOLS(s[yvar], s[['did']+xs], entity_effects=True, time_effects=True,
                 drop_absorbed=True, check_rank=False)
    if cluster == 'city':
        r = m.fit(cov_type='clustered', clusters=s['所属城市'])
    else:
        r = m.fit(cov_type='clustered', cluster_entity=True)
    return r

rows = []
print('=== 第一关：did -> 机制变量（双向FE + 城市聚类）===')
print(f'{"机制变量":16s} {"系数":>10s} {"t":>7s} {"p":>7s} {"N":>7s} {"基准均值":>11s}')
for c in CAND:
    r = run(c+'_w', d)
    if r is None:
        print(f'{c:16s}  样本不足'); continue
    b, t, p = r.params['did'], r.tstats['did'], r.pvalues['did']
    base = float(d.loc[d[c].notna(), c].mean())
    star = '***' if p<0.01 else ('**' if p<0.05 else ('*' if p<0.1 else ''))
    print(f'{c:16s} {b:10.4f} {t:7.2f} {p:7.3f}{star:3s} {int(r.nobs):7d} {base:11.4f}')
    rows.append(dict(变量=c, 系数=b, t值=t, p值=p, N=int(r.nobs), 基准均值=base))

print('\n=== 参照：did -> ln营收 ===')
r0 = run('ln营收', d)
print(f'{"ln营收":16s} {r0.params["did"]:10.4f} {r0.tstats["did"]:7.2f} {r0.pvalues["did"]:7.3f}*** {int(r0.nobs):7d}')

import os
os.makedirs(r'D:\cxdownload\机制分析', exist_ok=True)
pd.DataFrame(rows).to_csv(r'D:\cxdownload\机制分析\第一步_did对机制变量.csv',
                          index=False, encoding='utf-8-sig')
print('\n已保存')
