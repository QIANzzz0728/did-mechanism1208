import pandas as pd, numpy as np
from linearmodels.panel import PanelOLS
import warnings
warnings.filterwarnings('ignore')

d = pd.read_stata(r'D:\cxdownload\跨境电商综试区\合并_公司年度_DID.dta', convert_categoricals=False)
d['ln营收'] = np.log(d['营业总收入'].where(d['营业总收入'] > 0))
d['lnEmploy'] = pd.Series(np.log(d['Employ'].where(d['Employ'] > 0)), index=d.index)
a,b = np.nanpercentile(d['lnEmploy'],[1,99]); d['lnEmploy'] = d['lnEmploy'].clip(a,b)
d['lnEmploy_c'] = d['lnEmploy'] - d['lnEmploy'].mean()
d['did_x_emp'] = d['did']*d['lnEmploy_c']

print('corr(lnEmploy, Size) =', round(d[['lnEmploy','Size']].corr().iloc[0,1],4))
print('corr(lnEmploy, Lev)  =', round(d[['lnEmploy','Lev']].corr().iloc[0,1],4))

d['emp_pre'] = d.groupby('证券代码')['lnEmploy'].transform(
    lambda x: np.nanmean(x[d.loc[x.index,'year']<=2014]) if (d.loc[x.index,'year']<=2014).any() else np.nan)
print('corr(事前员工, Size) =', round(d[['emp_pre','Size']].corr().iloc[0,1],4))
med = d['emp_pre'].median()
d['HighEmp'] = np.where(d['emp_pre'].isna(), np.nan, (d['emp_pre']>med).astype(float))
d['did_x_High'] = d['did']*d['HighEmp']

CTRL = ['Size','Lev','ROA','Growth','Cashflow','Top1','SOE','Dual','Big4','ListAge']

def fit(yv, xv):
    df = d.dropna(subset=[yv]+xv).copy()
    s = df.set_index(['证券代码','year'])
    m = PanelOLS(s[yv], s[xv], entity_effects=True, time_effects=True,
                 drop_absorbed=True, check_rank=False)
    return m.fit(cov_type='clustered', clusters=s['所属城市'])

print('\n=== 事前调节：是否含 Size 的对比 ===')
for tag, ctrl in [('含 Size（原设定）', CTRL), ('不含 Size', [c for c in CTRL if c!='Size'])]:
    r = fit('ln营收', ['did','did_x_High']+ctrl)
    print(f'{tag:16s} did={r.params["did"]:+8.4f}(t={r.tstats["did"]:+5.2f})  '
          f'did×High={r.params["did_x_High"]:+8.4f}(t={r.tstats["did_x_High"]:+5.2f})  N={int(r.nobs)}')

print('\n=== 当期调节：是否含 Size 的对比 ===')
for tag, ctrl in [('含 Size（原设定）', CTRL), ('不含 Size', [c for c in CTRL if c!='Size'])]:
    r = fit('ln营收', ['did','did_x_emp','lnEmploy_c']+ctrl)
    print(f'{tag:16s} did={r.params["did"]:+8.4f}(t={r.tstats["did"]:+5.2f})  '
          f'did×lnEmp={r.params["did_x_emp"]:+8.4f}(t={r.tstats["did_x_emp"]:+5.2f})  N={int(r.nobs)}')

print('\n=== 当期调节：不同 y 的稳健性 ===')
for yv in ['ln营收']:
    r = fit(yv, ['did','did_x_emp','lnEmploy_c']+CTRL)
    print(f'  {yv}: did×lnEmp={r.params["did_x_emp"]:+.4f} (t={r.tstats["did_x_emp"]:+.2f})')

print('\n=== 分年：政策后效应是否随时间恶化（全样本）===')
d['ry'] = d['相对年份']
for k in [-3,-2,0,1,2,3,4,5]:
    d[f'ev_{k}'] = (d['ry']==k).astype(float)
evs = [f'ev_{k}' for k in [-3,-2,0,1,2,3,4,5]]
r = fit('ln营收', evs+CTRL)
for c in evs:
    if c in r.params.index:
        print(f'  {c}: {r.params[c]:+.4f} (t={r.tstats[c]:+.2f})')
