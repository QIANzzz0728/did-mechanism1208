import pandas as pd, numpy as np, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from linearmodels.panel import PanelOLS
import warnings
warnings.filterwarnings('ignore')

rcParams['font.sans-serif'] = ['Microsoft YaHei','SimHei']
rcParams['axes.unicode_minus'] = False

OUT = r'D:\cxdownload\机制分析'
os.makedirs(OUT, exist_ok=True)
P = r'D:\cxdownload\跨境电商综试区\合并_公司年度_DID.dta'

C1, C2, C3 = '#C0392B', '#2C6E9B', '#8C8C8C'
GREY, LIGHT = '#595959', '#E8E8E8'

d = pd.read_stata(P, convert_categoricals=False)
d['ln营收'] = np.log(d['营业总收入'].where(d['营业总收入'] > 0))
d['lnEmploy'] = np.log(d['Employ'].where(d['Employ'] > 0))

def wins(s, lo=1, hi=99):
    a,b = np.nanpercentile(s,[lo,hi]); return s.clip(a,b)
d['lnEmploy'] = wins(d['lnEmploy'])
d['lnEmploy_c'] = d['lnEmploy'] - d['lnEmploy'].mean()
d['did_x_emp'] = d['did'] * d['lnEmploy_c']

CTRL = ['Size','Lev','ROA','Growth','Cashflow','Top1','SOE','Dual','Big4','ListAge']

xv = ['did','did_x_emp','lnEmploy_c'] + CTRL
df = d.dropna(subset=['ln营收']+xv).copy()
s = df.set_index(['证券代码','year'])
m = PanelOLS(s['ln营收'], s[xv], entity_effects=True, time_effects=True,
             drop_absorbed=True, check_rank=False)
r = m.fit(cov_type='clustered', clusters=s['所属城市'])

b1, b2 = r.params['did'], r.params['did_x_emp']
vb1, vb2 = r.cov.loc['did','did'], r.cov.loc['did_x_emp','did_x_emp']
cv = r.cov.loc['did','did_x_emp']

# 边际效应：M 在样本内的 1%~99% 范围
grid = np.linspace(np.percentile(df['lnEmploy_c'],1), np.percentile(df['lnEmploy_c'],99), 200)
me = b1 + b2*grid
se = np.sqrt(vb1 + grid**2*vb2 + 2*grid*cv)
lo, hi = me - 1.96*se, me + 1.96*se

fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9),
                         gridspec_kw={'width_ratios':[1.15, 1]})

# ---------- 左：调节效应边际图 ----------
ax = axes[0]
ax.fill_between(grid, lo*100, hi*100, color=C2, alpha=0.16, lw=0, zorder=1)
ax.plot(grid, me*100, color=C2, lw=2.6, zorder=3)
ax.axhline(0, color='#BFBFBF', lw=1, ls=(0,(4,3)), zorder=2)
ax.axvline(0, color='#BFBFBF', lw=1, ls=(0,(1,3)), zorder=2)

# 零点标注
zero_m = -b1/b2
if grid.min() < zero_m < grid.max():
    ax.plot([zero_m], [0], 'o', ms=8, mfc='white', mec=C3, mew=2, zorder=5)
    ax.annotate(f'效应转正点\n员工数为均值的 {np.exp(zero_m):.1f} 倍',
                xy=(zero_m, 0), xytext=(zero_m+0.12, -2.35),
                fontsize=9, color=C3,
                arrowprops=dict(arrowstyle='-', color=C3, lw=0.9))

ax.annotate(f'{b1*100:.1f}%', xy=(grid.min(), me[0]*100),
            xytext=(4, 6), textcoords='offset points', fontsize=9.5,
            color=C2, fontweight='bold')

ax.set_xlabel('就业规模（对数，相对样本均值中心化）', color=GREY, fontsize=10)
ax.set_ylabel('政策对 ln(营业收入) 的边际效应（%）', color=GREY, fontsize=10)
ax.set_ylim(-15, 15)
ax.set_title('（a）调节效应：政策效应随企业用工规模变化', fontsize=11.5,
             color='#262626', loc='left', pad=10)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.grid(axis='y', color=LIGHT, lw=0.8, zorder=0); ax.set_axisbelow(True)
ax.text(0.98, 0.04, f'did×ln(员工数) = {b2:.4f}（t = {r.tstats["did_x_emp"]:.2f}）',
        transform=ax.transAxes, ha='right', fontsize=9, color=GREY)

# ---------- 右：X→M 系数对比 ----------
ax2 = axes[1]
rows = [
    ('ln(员工数)', 0.0509, 3.43, True),
    ('现金流/总资产', -0.0029, -1.98, True),
    ('管理费用率', 0.0515, 1.61, False),
]
ypos = np.arange(len(rows))[::-1]
for i, (lab, b, t, sig) in enumerate(rows):
    col = C1 if sig else '#BFBFBF'
    ax2.barh(ypos[i], b, height=0.46, color=col, alpha=0.88, zorder=3)
    tx = max(b, 0) + 0.0045
    ax2.text(tx, ypos[i], f'{b:+.4f}  (t={t:+.2f})',
             va='center', ha='left', fontsize=9.0,
             color=col if sig else '#8C8C8C',
             fontweight='bold' if sig else 'normal')
ax2.axvline(0, color='#595959', lw=1.1, zorder=2)
ax2.set_yticks(ypos); ax2.set_yticklabels([r[0] for r in rows], fontsize=9.6)
ax2.set_xlim(-0.024, 0.092)
ax2.set_xlabel('政策变量 did 的估计系数', color=GREY, fontsize=10)
ax2.set_title('（b）机制检验：政策是否驱动了机制变量', fontsize=11.5,
              color='#262626', loc='left', pad=10)
for sp in ('top','right'): ax2.spines[sp].set_visible(False)
ax2.grid(axis='x', color=LIGHT, lw=0.8, zorder=0); ax2.set_axisbelow(True)
ax2.text(0.02, -0.20, '深色=显著，灰色=不显著；括号内为城市聚类 t 值',
         transform=ax2.transAxes, fontsize=8.4, color='#8C8C8C')

fig.tight_layout(rect=[0,0.03,1,0.93])
fig.suptitle('机制分析：综试区政策通过「业务落地与用工扩张」影响企业营收',
             fontsize=13.5, fontweight='bold', color='#262626', y=0.985)
fig.savefig(os.path.join(OUT,'图1_机制检验与调节效应.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print('图1 完成')

# ---------- 图2：高低用工扩张组的动态效应 ----------
d['lnEmploy_pre'] = d.groupby('证券代码')['lnEmploy'].transform(
    lambda x: np.nanmean(x[d.loc[x.index,'year'] <= 2014]) if (d.loc[x.index,'year']<=2014).any() else np.nan)
med = d['lnEmploy_pre'].median()
d['HighEmp'] = (d['lnEmploy_pre'] > med).astype(float)
d.loc[d['lnEmploy_pre'].isna(), 'HighEmp'] = np.nan

WIN = list(range(-5, 5))
def event_dummies(data, lo=-5, hi=4, base=-1):
    out = {}
    ry = data['相对年份']
    for k in list(range(lo, hi+1)):
        if k == base: continue
        col = f'ev_{k}'
        out[col] = ((ry == k)).astype(float)
        # 端点归并
        if k == lo: out[col] = (ry <= lo).astype(float)
        if k == hi: out[col] = (ry >= hi).astype(float)
    return pd.DataFrame(out, index=data.index)

d2 = d[d['相对年份'].notna() & d['HighEmp'].notna()].copy()
E = event_dummies(d2)
for c in E.columns: d2[c] = E[c]
evs = [c for c in E.columns]

fig, ax = plt.subplots(figsize=(9.4, 4.9))
cols = {1.0: C1, 0.0: C2}
labs = {1.0: '用工扩张型（政策前员工规模高于中位数）', 0.0: '用工精简型（低于中位数）'}
for grp in [0.0, 1.0]:
    sub = d2[d2['HighEmp'] == grp]
    xs = evs + CTRL          # 事件研究不再放 did：ev 已覆盖全部政策后期，同放会共线
    dd = sub.dropna(subset=['ln营收']+xs).copy()
    ss = dd.set_index(['证券代码','year'])
    mm = PanelOLS(ss['ln营收'], ss[xs], entity_effects=True, time_effects=True,
                  drop_absorbed=True, check_rank=False)
    rr = mm.fit(cov_type='clustered', clusters=ss['所属城市'])
    ks, bs, los, his = [], [], [], []
    for c in evs:
        if c not in rr.params.index:      # 该期在子样本中被吸收/无观测
            continue
        k = int(c.split('_')[1])
        bs.append(rr.params[c]); s_e = rr.std_errors[c]
        ks.append(k); los.append(rr.params[c]-1.96*s_e); his.append(rr.params[c]+1.96*s_e)
    o = np.argsort(ks); ks = np.array(ks)[o]; bs = np.array(bs)[o]
    los = np.array(los)[o]; his = np.array(his)[o]
    ks = np.append(ks, -1); bs = np.append(bs, 0); los = np.append(los, 0); his = np.append(his, 0)
    o2 = np.argsort(ks)
    ax.errorbar(ks[o2], bs[o2], yerr=[bs[o2]-los[o2], his[o2]-bs[o2]],
                fmt='o-', ms=5, lw=1.9, capsize=3.2, elinewidth=1.2,
                color=cols[grp], label=labs[grp], zorder=4 if grp==1 else 3,
                alpha=0.95)

ax.axhline(0, color='#595959', lw=1, ls=(0,(4,3)), zorder=2)
ax.axvline(-1, color='#BFBFBF', lw=1, ls=(0,(1,3)), zorder=1)
ax.set_xlabel('相对综试区获批年份（0 = 获批当年，−1 = 基准期）', color=GREY, fontsize=10)
ax.set_ylabel('对 ln(营业收入) 的效应', color=GREY, fontsize=10)
ax.set_title('图2　分用工类型的政策动态效应（95% 置信区间）', fontsize=12.5,
             color='#262626', loc='left', pad=12)
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.grid(axis='y', color=LIGHT, lw=0.8); ax.set_axisbelow(True)
ax.legend(loc='lower left', frameon=False, fontsize=9.3, handlelength=2.4)
ax.set_xticks(list(range(-5,5)))

fig.tight_layout()
fig.savefig(os.path.join(OUT,'图2_分用工类型动态效应.png'), dpi=300, bbox_inches='tight')
plt.close(fig)
print('图2 完成')
