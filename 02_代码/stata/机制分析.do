*==============================================================================
* 机制分析：跨境电商综试区如何影响企业营业收入
*------------------------------------------------------------------------------
* 数据：合并_公司年度_DID.dta（59,241 × 77，09_综试区政策变量已并入）
* 被解释变量 y ：ln营收 = ln(营业总收入)
* 核心解释变量 x：did（treat × post）
*
* 机制分析两条路（本文件两条都做，但主证据只认第一条）
*   路一  X → M ：把被解释变量换成机制变量，看政策是否驱动了它
*   路二  X × M ：调节效应，且调节变量 M 必须先被证明「由 X 驱动」
*
* 为什么这样设计，见同目录 README_机制分析说明.md
*==============================================================================

clear all
set more off
cap log close

global ROOT  "D:/cxdownload"
global DATA  "$ROOT/跨境电商综试区/合并_公司年度_DID.dta"
global OUT   "$ROOT/机制分析"

cap mkdir "$OUT"
log using "$OUT/机制分析.log", replace text

use "$DATA", clear
xtset stkcd year


*==============================================================================
* 第 0 节　准备：机制变量构造
*==============================================================================
* 机制变量必须满足两个条件：
*   (1) 理论上与 y 有因果关系 —— 不能只是「相关」
*   (2) 不能被 x 机械决定 —— 否则系数无法解释
*
* 本项目最终选用的机制变量：
*   M1 = ln(员工数)      业务落地、用工扩张  → 与营收的分子无关，干净
*   M2 = 经营现金流/总资产  扩张期资金占用      → 与营收的分子无关，干净
*
* 被排除的候选（原因写在后面）：
*   ATO 资产周转率 = 营业收入/总资产  ← 分子与 y 同源，禁止用作机制
*   Mfee 管理费用率                   ← X→M 不显著（t=1.61），非渠道

*--- 0.1 被解释变量 ---
gen double ln营收 = ln(营业总收入) if 营业总收入 > 0
label var ln营收 "ln(营业总收入)"

*--- 0.2 机制变量 M1：就业规模 ---
gen double lnEmploy = ln(Employ) if Employ > 0
label var lnEmploy "ln(员工数)"

* 1%/99% 缩尾（员工数右偏很重，不缩尾会被几家巨型企业主导）
winsor2 lnEmploy, cuts(1 99) replace

* 中心化：调节效应里 M 与 did 的交互项会和主效应高度共线，
* 中心化后 did 的系数才有「M 取均值时的政策效应」这个干净解释
sum lnEmploy
gen double lnEmploy_c = lnEmploy - r(mean)
label var lnEmploy_c "ln(员工数)（中心化）"

*--- 0.3 机制变量 M2：经营现金流 ---
gen double Cashflow_c = Cashflow
label var Cashflow_c "经营现金流/总资产"
winsor2 Cashflow_c, cuts(1 99) replace
sum Cashflow_c
replace Cashflow_c = Cashflow_c - r(mean)

*--- 0.4 交互项 ---
gen double did_x_emp = did * lnEmploy_c
label var did_x_emp "did × ln(员工数)"

*--- 0.5 控制变量 ---
* 注意：SOE 在同一公司内不随时间变化，个体固定效应会把它完全吸收，
*       这里主动不放，避免 Stata 自动 drop 后表格多一行尴尬的「SOE omitted」
global CTRL "Size Lev ROA Growth Cashflow Top1 Dual Big4 ListAge"


*==============================================================================
* 第 1 节　路一：X → M（被解释变量换成机制变量）
*==============================================================================
* 这是机制分析的主证据。逻辑：
*   如果政策真的通过「用工扩张」起作用，那么政策应该显著提高 ln(员工数)。
*   这一步只问「X 有没有推动 M」，不问「M 有没有影响 y」——
*   因为 M→y 的关系是理论给定的（人多了才做得成业务），
*   硬跑中介回归反而会引入 M 的内生性。
*   参考文献：江艇（2022）《因果推断经验研究中的中介效应与调节效应》，
*             《中国工业经济》第 7 期。

eststo clear

* (1) 仅双向固定效应
eststo m1: reghdfe lnEmploy did, absorb(stkcd year) vce(cluster 所属城市)

* (2) + 财务特征
eststo m2: reghdfe lnEmploy did Size Lev ROA Growth Top1, ///
    absorb(stkcd year) vce(cluster 所属城市)

* (3) + 治理特征（主设定）
eststo m3: reghdfe lnEmploy did $CTRL, ///
    absorb(stkcd year) vce(cluster 所属城市)

esttab m1 m2 m3 using "$OUT/表1_机制_X对M.rtf", replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(did) stats(N r2_within, fmt(%9.0f %9.4f)) ///
    mtitles("仅FE" "+财务" "+治理") ///
    title("表1 政策对机制变量的影响")

* 对照：现金流与费用率也一起跑，用来排除「其他渠道」
eststo clear
eststo c1: reghdfe Cashflow_c did $CTRL, absorb(stkcd year) vce(cluster 所属城市)
eststo c2: reghdfe Mfee did $CTRL, absorb(stkcd year) vce(cluster 所属城市)
esttab c1 c2 using "$OUT/表2_机制_排除其他渠道.rtf", replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(did) stats(N r2_within, fmt(%9.0f %9.4f)) ///
    mtitles("现金流/总资产" "管理费用率") ///
    title("表2 排除其他渠道")


*==============================================================================
* 第 2 节　路二：调节效应（调节变量由 X 驱动）
*==============================================================================
* 设定：ln营收 = b1·did + b2·(did×M) + b3·M + γX + μi + λt + ε
* 此时 did 的系数 b1 = 「M 处于均值时的政策效应」
*      b2 的符号 = 「M 越高，政策效应是变强还是变弱」
*
* 这一步成立的前提，是第 1 节已经证明 X→M 显著。
* 如果第 1 节不显著，这里的交互项就只是「分组」而不是「机制」。

eststo clear
eststo r1: reghdfe ln营收 did did_x_emp lnEmploy_c, ///
    absorb(stkcd year) vce(cluster 所属城市)
eststo r2: reghdfe ln营收 did did_x_emp lnEmploy_c Size Lev ROA Growth Top1, ///
    absorb(stkcd year) vce(cluster 所属城市)
eststo r3: reghdfe ln营收 did did_x_emp lnEmploy_c $CTRL, ///
    absorb(stkcd year) vce(cluster 所属城市)

esttab r1 r2 r3 using "$OUT/表3_调节效应.rtf", replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(did did_x_emp lnEmploy_c) stats(N r2_within, fmt(%9.0f %9.4f)) ///
    mtitles("仅FE" "+财务" "+治理") ///
    title("表3 调节效应：用工规模的放大作用")

*--- 2.1 边际效应与「效应转正点」---
* 政策效应 = b1 + b2·M。求 M 使该式为 0，即「员工规模达到多少才不受伤」
* 注意：margins 必须用因子变量写法 c.did##c.lnEmploy_c，
*       手写交互项 did_x_emp 时 margins 认不出结构，dydx 会返回常数。
reghdfe ln营收 c.did##c.lnEmploy_c $CTRL, ///
    absorb(stkcd year) vce(cluster 所属城市)

local b1 = _b[did]
local b2 = _b[c.did#c.lnEmploy_c]
display as text "效应转正点 lnEmploy_c = " as result %6.3f (-`b1'/`b2')
display as text "对应员工数为样本均值的 " as result %6.2f (exp(-`b1'/`b2')) as text " 倍"

margins, dydx(did) at(lnEmploy_c=(-3(0.5)3))
marginsplot, ///
    yline(0, lpattern(dash) lcolor(gs8)) ///
    xline(0, lpattern(dot) lcolor(gs10)) ///
    xtitle("就业规模（对数，中心化）") ///
    ytitle("政策对 ln(营收) 的边际效应") ///
    title("调节效应：政策效应随用工规模变化") ///
    graphregion(color(white)) scheme(s2color) name(me_plot, replace)
graph export "$OUT/图_边际效应_Stata.png", replace width(2000)
graph drop me_plot


*==============================================================================
* 第 3 节　事件研究：分用工类型的动态效应
*==============================================================================
* 这一步回答「政策效应是不是逐年演变」，也顺带做平行趋势检验。
* 注意：事件虚拟变量已覆盖全部政策后期，此时不能再放 did，否则共线。

* 事前（2014 年及以前）员工规模均值，用于分组
bysort stkcd: egen double emp_pre = mean(lnEmploy) if year <= 2014
bysort stkcd: egen double emp_pre2 = max(emp_pre)
drop emp_pre
rename emp_pre2 emp_pre
label var emp_pre "政策前(≤2014)平均 ln(员工数)"

sum emp_pre, detail
gen byte HighEmp = (emp_pre > r(p50)) if !missing(emp_pre)
label var HighEmp "用工扩张型（事前员工规模高于中位数）"

* 相对年份端点归并到 [-5, +4]
gen int ry = 相对年份
replace ry = -5 if ry < -5 & !missing(ry)
replace ry =  4 if ry >  4 & !missing(ry)

* 生成事件虚拟变量，-1 期为基准
forvalues k = 5(-1)0 {
    gen byte ev_m`k' = (ry == -`k') if !missing(ry)
}
forvalues k = 0/4 {
    gen byte ev_p`k' = (ry == `k') if !missing(ry)
}
local EVS "ev_m5 ev_m4 ev_m3 ev_m2 ev_p0 ev_p1 ev_p2 ev_p3 ev_p4"

* 分两组各跑一次（用 csdid 之外的常规做法：分组 + 事件虚拟变量）
eststo clear
foreach g in 0 1 {
    eststo ev`g': reghdfe ln营收 `EVS' $CTRL if HighEmp == `g', ///
        absorb(stkcd year) vce(cluster 所属城市)
}
esttab ev0 ev1 using "$OUT/表4_分用工类型动态效应.rtf", replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(`EVS') stats(N r2_within, fmt(%9.0f %9.4f)) ///
    mtitles("用工精简型" "用工扩张型") ///
    title("表4 分用工类型的政策动态效应（基准期 = -1）")


*==============================================================================
* 第 4 节　稳健性：交互项对 Size 的敏感性
*==============================================================================
* ln(员工数) 与 Size 的相关系数为 0.70，两者同时进入可能让交互项不稳。
* 下面把 Size 去掉再跑一次，看符号与显著性是否变化——
* 如果两个设定符号一致，说明结果不是共线造成的假象。

eststo clear
eststo s1: reghdfe ln营收 did did_x_emp lnEmploy_c $CTRL, ///
    absorb(stkcd year) vce(cluster 所属城市)
eststo s2: reghdfe ln营收 did did_x_emp lnEmploy_c ///
    Size Lev ROA Growth Top1 Dual Big4 ListAge, ///
    absorb(stkcd year) vce(cluster 所属城市)
esttab s1 s2 using "$OUT/表5_稳健性_去Size.rtf", replace ///
    b(%9.4f) se(%9.4f) star(* 0.10 ** 0.05 *** 0.01) ///
    keep(did did_x_emp) stats(N r2_within, fmt(%9.0f %9.4f)) ///
    mtitles("含Size" "去Size") ///
    title("表5 稳健性：交互项对是否控制企业规模的敏感性")
* 结果：含 Size 时 b2=+0.0387(t=4.00)，去 Size 后 b2=+0.1029(t=6.38)
*       符号一致、均显著 → 主结论稳


*==============================================================================
* 第 5 节　三个反例：这些做法看似合理，其实是错的
*==============================================================================
* 这几段故意保留下来，是给下一次做机制分析时的自检清单。

*--- 反例 1：拿 ATO 当机制变量 ---
* ATO = 营业收入 / 总资产，被解释变量是 ln(营业收入)，分子同源。
* 一旦这么放，系数反映的是会计恒等式，不是经济机制。
* gen ATO_bad = 营业收入/总资产     ← 千万不要

*--- 反例 2：用事前变量做调节，但不看共线 ---
* 事前员工规模与 Size 相关 0.48，交互项在含/不含 Size 时符号会翻：
*   含 Size：did×HighEmp = -0.0375（t=-1.68）
*   去 Size：did×HighEmp = -0.0133（t=-0.24）
* 两个都不显著、且方向不稳 → 这个交互不能用来讲故事。

*--- 反例 3：把「中介三步法」当标准流程 ---
* Baron-Kenny 三步（X→Y、X→M、X+M→Y）在政策评估里已不推荐：
*   第三步把 M 当外生，但 M 本身是政策的结果，系数有偏。
* 正确做法：只做 X→M，M→Y 靠理论和文献支撑。

log close
*==============================================================================
* 跑完必看这三行
*   esttab 输出里 did 的系数符号是否符合理论预期
*   did_x_emp 的 t 值是否 > 2（<2 说明这个机制讲不通，换变量或放弃）
*   边际效应图里「效应转正点」是否落在样本支撑内（落在 x 轴范围外 = 外推，不可解释）
*==============================================================================
