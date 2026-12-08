"""
01_build_mech.py
----------------
构造机制分析所需的变量，并输出一份可直接在 Stata 里 use 的数据集。

输入的机制候选有 20 个（见 00_screen_mechanisms.py 的筛选结果），
最终只保留两个：就业规模、经营现金流。原因见 README 第三节。

用法：
    python 01_build_mech.py
输出：
    D:\\cxdownload\\机制分析\\合并_公司年度_机制.dta
"""
import os
import numpy as np
import pandas as pd

SRC = r'D:\cxdownload\跨境电商综试区\合并_公司年度_DID.dta'
OUT_DIR = r'D:\cxdownload\机制分析'
OUT = os.path.join(OUT_DIR, '合并_公司年度_机制.dta')

os.makedirs(OUT_DIR, exist_ok=True)
d = pd.read_stata(SRC, convert_categoricals=False)


def winsor(s, lo=1, hi=99):
    """按分位数缩尾。员工数右偏极重，不缩尾会被几家巨型企业主导。"""
    a, b = np.nanpercentile(s.dropna(), [lo, hi])
    return s.clip(a, b)


# ---------- 被解释变量 ----------
d['ln营收'] = np.log(d['营业总收入'].where(d['营业总收入'] > 0))

# ---------- 机制变量 M1：就业规模 ----------
d['lnEmploy'] = winsor(np.log(d['Employ'].where(d['Employ'] > 0)))
d['lnEmploy_c'] = d['lnEmploy'] - d['lnEmploy'].mean()   # 中心化，供调节效应用

# ---------- 机制变量 M2：经营现金流（与营收无同源关系）----------
d['Cashflow_c'] = winsor(d['Cashflow'])
d['Cashflow_c'] = d['Cashflow_c'] - d['Cashflow_c'].mean()

# ---------- 交互项 ----------
d['did_x_emp'] = d['did'] * d['lnEmploy_c']
d['did_x_cf'] = d['did'] * d['Cashflow_c']

# ---------- 事前值（2014 年及以前，综试区首批 2015-03 批复前）----------
def pre_mean(col):
    """每家公司 2014 年及以前的均值，广播到该公司所有年份。"""
    yr = d['year']
    tmp = d.loc[yr <= 2014].groupby('证券代码')[col].mean()
    return d['证券代码'].map(tmp)

d['lnEmploy_pre'] = pre_mean('lnEmploy')
d['Cashflow_pre'] = pre_mean('Cashflow_c')

med = d['lnEmploy_pre'].median()
d['HighEmp'] = np.where(d['lnEmploy_pre'].isna(), np.nan,
                        (d['lnEmploy_pre'] > med).astype(float))
d['did_x_HighEmp'] = d['did'] * d['HighEmp']

# ---------- 相对年份端点归并（事件研究用）----------
d['ry'] = d['相对年份'].clip(-5, 4)

# ---------- 输出 ----------
keep = ['证券代码', 'stkcd', 'year', '所属城市', 'ln营收', '营业总收入', 'did',
        'treat', 'post', '相对年份', 'ry', 'Size', 'Lev', 'ROA', 'Growth',
        'Cashflow', 'Top1', 'Dual', 'Big4', 'ListAge',
        'lnEmploy', 'lnEmploy_c', 'Cashflow_c', 'did_x_emp', 'did_x_cf',
        'lnEmploy_pre', 'Cashflow_pre', 'HighEmp', 'did_x_HighEmp']
out = d[[c for c in keep if c in d.columns]].copy()

# Stata 变量名不能含中文以外的特殊字符，这里保留中文名（Stata 14+ 支持）
out.to_stata(OUT, write_index=False, version=118)
print(f'已输出 {OUT}  shape={out.shape}')
print('\n机制变量描述：')
for c in ['lnEmploy', 'lnEmploy_c', 'Cashflow_c', 'lnEmploy_pre']:
    s = out[c]
    print(f'  {c:14s} 均值={s.mean():9.4f}  标准差={s.std():9.4f}  非缺失={s.notna().sum()}')
print(f'\n事前分组：高 {int((out.HighEmp==1).sum()/1):,} 个观测 / '
      f'低 {int((out.HighEmp==0).sum()):,} 个观测')
print(f'两组公司数：高 {out.loc[out.HighEmp==1,"证券代码"].nunique():,} 家 / '
      f'低 {out.loc[out.HighEmp==0,"证券代码"].nunique():,} 家')
