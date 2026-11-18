"""Update only section 6.3 using read-only result JSON; no model is rerun."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
paper = ROOT / 'paper/example.tex'
original = (ROOT / 'paper/build_6_3/example_before_6_3.tex').read_text(encoding='utf-8')
data = json.loads((ROOT / 'results/problem3_adaptive.json').read_text(encoding='utf-8'))
dates = list(data['paper'])
start = original.index(r'\subsection{求解结果与分析}', original.index(r'\section{问题三：'))
end = original.index(r'\section{问题四：', start)

def row(values):
    return ' & '.join(values) + r' \\' + '\n' + r'\hline' + '\n'

def group(padding='2.5'):
    return r'''\begingroup
\zihao{5}
\captionsetup{font={minusfour,bf},labelsep=quad}
\renewcommand{\arraystretch}{1.24}
\setlength{\tabcolsep}{''' + padding + r'''pt}
\setlength{\arrayrulewidth}{0.4pt}
'''

def table_start(caption, label, columns):
    return r'''\begin{table}[H]
\centering
\zihao{5}
\caption{\heiti ''' + caption + '}\n' + r'\label{' + label + '}\n' + r'\begin{tabularx}{\textwidth}{' + columns + '}\n' + r'\hline' + '\n'

def table_end(note):
    return r'''\end{tabularx}
\par\smallskip
{\raggedright 注：''' + note + r'''\par}
\end{table}
'''

def figure(name, caption, label, width='0.98'):
    return r'''
\begin{figure}[H]
\centering
\captionsetup{font={minusfour,bf},labelsep=quad}
\includegraphics[width=''' + width + r'\textwidth]{figures/' + name + '.pdf}\n' + r'\caption{\heiti ' + caption + '}\n' + r'\label{' + label + '}\n' + r'\end{figure}' + '\n'

columns_date = r'|*{4}{>{\hsize=1.14\hsize\linewidth=\hsize\centering\arraybackslash}X|>{\hsize=.86\hsize\linewidth=\hsize\centering\arraybackslash}X|}'
date_header = [r'\multicolumn{2}{' + ('|c|' if i == 0 else 'c|') + '}{' + d.replace('-0', '.').replace('-', '.') + '}' for i,d in enumerate(dates)]
section = r'''\subsection{求解结果与分析}
以下先展示2025年3月20日、6月21日、9月23日和12月21日的动态融合滚动方案，再比较不同信息使用方式的费用，并评价紧急购电、能源利用和预测效果。年度回测的统计范围为2025年2月1日至12月31日，共$334$天；本节全期指标均采用这一范围。

'''
section += group()
section += table_start('问题三指定日期调整后购电量及全天购电费', 'tab:p3_purchase', columns_date)
section += row(date_header)
section += row(['时间段', '购电量'] * 4)
for h in [10,12,14,16,18,20]:
    values = []
    for d in dates:
        values.extend([f'{h}:00--{h}:10', f"{data['paper'][d]['table1'][f'{h}:00-{h}:10']:.3f}"])
    section += row(values)
for label, key, precision in [('全天调整后购电量', '全天购电量', 3), ('全天购电费', '全天购电费', 3), ('日末预报权重', 'weight', 3)]:
    values = []
    for i,d in enumerate(dates):
        value = data['paper'][d]['weight'] if key == 'weight' else data['paper'][d]['table1'][key]
        values.append(r'\multicolumn{2}{' + ('|c|' if i == 0 else 'c|') + r'}{\shortstack{\rule{0pt}{12pt}' + label + r'\\[2pt]' + f'{value:.{precision}f}' + '}}')
    section += row(values)
section += table_end(r'电量单位为kWh，费用单位为元，权重无量纲。指定时段和全天电量均为调整后合同电量，不含紧急购电；全天费用按式\eqref{eq:p3cost}结算，含合同调整及紧急购电费用。')

section += '\n' + table_start('问题三指定日期的储能充放电量与首末储电量', 'tab:p3_storage', r'|>{\centering\arraybackslash}p{2.15cm}|*{8}{>{\centering\arraybackslash}X|}')
section += r'\multirow{2}{*}{节点区间} & ' + ' & '.join(v.replace('{|c|}', '{c|}') for v in date_header) + r' \\' + '\n' + r'\cline{2-9}' + '\n'
section += row([''] + ['充电量', '放电量'] * 4)
for b in range(6):
    values = [f'{4*b}:10--{4*b+4}:00']
    for d in dates:
        block = data['paper'][d]['table2']['blocks'][b]
        values.extend(f'{block[k]:.1f}' for k in ['charge', 'discharge'])
    section += row(values)
for label, key in [('日初储电量', 's0'), ('日末储电量', 'sT')]:
    section += row([label] + [r'\multicolumn{2}{c|}{' + f"{data['paper'][d]['table2'][key]:.1f}" + '}' for d in dates])
section += table_end('电量单位均为kWh；日初、日末分别为0:00和24:00。分块沿用回测结果，以0:10至24:00的节点标签顺序每24项累加；节点区间不是自然时钟的4小时区间。同一分块内充、放电量均为正不代表同一时段同时充放电。')

section += '\n' + table_start('问题三指定日期的紧急购电量', 'tab:p3_emergency', columns_date)
section += row(date_header)
section += row(['时间段', '购电量'] * 4)
for i in range(max(len(data['paper'][d]['table3']) for d in dates)):
    values = []
    for d in dates:
        records = data['paper'][d]['table3']
        values.extend([records[i][0].replace('-', '--'), f'{records[i][1]:.3f}'] if i < len(records) else ['--', '--'])
    section += row(values)
section += table_end('电量单位为kWh；连续紧急购电时段合并列示，电量为对应时间段内的累计值；“--”表示无更多记录。')
section += r'\endgroup' + '\n'

section += figure('fig_p3_four_dates_changed', '指定日期调整后购电与紧急购电的日内变化', 'fig:p3_four_dates')
section += r'''
表\ref{tab:p3_purchase}--\ref{tab:p3_emergency}与图\ref{fig:p3_four_dates}表明，四日调整后购电均随时段变化，晚间部分时段购电较多；12月21日的全天购电量与费用最高，6月21日最低。紧急购电则具有局部集中性：6月21日主要发生在凌晨，9月23日集中于午后至晚间，12月21日仅在8:00--8:10少量补购。日购电规模与紧急缺口并不简单同步，因此还需用全期费用和尾部指标评估方案。

'''
section += group('4')
section += table_start('问题三不同信息使用方式的2025年2--12月回测结果', 'tab:p3_strategy', r'|>{\centering\arraybackslash}p{3.6cm}|*{4}{>{\centering\arraybackslash}X|}')
section += row(['策略', r'\shortstack{总费用\\（万元）}', r'\shortstack{紧急购电量\\（kWh）}', r'\shortstack{0:00计划量\\（万kWh）}', r'\shortstack{调整后电量\\（万kWh）}'])
for i,(label,key) in enumerate([('动态融合并滚动','dma_roll'), ('动态融合，仅0:00','dma_static'), ('只信新预报并滚动','fc_roll'), ('只信历史并滚动','hist_roll')]):
    m = data['metrics'][key]
    values = [label, f"{m['cost']/1e4:.3f}", f"{m['emergency_kwh']:.1f}", f"{m['plan_kwh']/1e4:.3f}", f"{m['adj_kwh']/1e4:.3f}"]
    if i == 0:
        section += r'\noalign{\hrule height 0.5pt}' + '\n'
        values = [r'\textbf{' + v + '}' for v in values]
    section += row(values)
    if i == 0:
        section += r'\noalign{\hrule height 0.5pt}' + '\n'
section += table_end('评价期共334天。总费用含合同结算、调整及紧急购电费用；计划量与调整后电量均不包含紧急购电。加粗行为本节展示的滚动方案。')
section += r'\endgroup' + '\n'
section += r'''
表\ref{tab:p3_strategy}中，滚动融合较“只信新预报”和“只信历史”分别节省$35.116$万元和$12.465$万元，说明在本次回测的滚动方案中，融合有助于降低费用。但相较同一融合模型仅在0:00决策，滚动调整多支出$4.044$万元，增幅约$0.30\%$，紧急购电量也有所增加。因此，新增预报并未使定时滚动在本次回测中获得净收益。可考虑仅在预计补购费用节省足以覆盖调整费用时触发更新；这一触发规则仍需另行回测，不能据现有结果视为已验证的改进。
'''
section += figure('fig_p3_weight_Fres', '评价期内日末光伏预报融合权重的变化', 'fig:p3_weight', '0.88')
section += r'''
图\ref{fig:p3_weight}展示每日末次更新后的预报权重，其全期均值为$0.399$，历史预测对应的平均权重为$0.601$。权重随日期波动，后半段多数日期低于$0.5$，表明融合模型在这些日期更依赖历史信息；这反映了信息贡献的变化，不能单凭权重大小判断最终预测误差或调度费用。

在上述策略比较的基础上，进一步从费用、补购风险、能源利用和预测偏离评价动态融合滚动方案。全期实际总费用为\SI{13394711.21}{元}；以全期实况已知、允许跨日连续储电的理想调度为参照，理想费用为\SI{12230383.65}{元}，实际多支出\SI{1164327.56}{元}，相对差额为$9.52\%$。理想调度的期初、期末储电量均为\SI{6000}{kWh}，实际回测分别约为\SI{8794.25}{kWh}和\SI{8464.08}{kWh}；因边界状态不同，该费用差是既有口径下的经济性参照，不能全部归因于预测误差，也不等同于相同储电边界下的严格最优性差距。
'''
section += figure('fig_value_regret_p3_Fres', '动态融合滚动方案相对全期完全信息调度的逐日费用差', 'fig:p3_cost_gap', '0.88')
section += r'''
图\ref{fig:p3_cost_gap}显示，费用差在多数日期为正，少数日期出现明显尖峰，6月1日达到约$2.939$万元。由于两种方案的跨日储电路径不同，个别日期的费用差可为负，判断经济性应采用整个评价期的费用总和，不能据某一天低于理想方案就推断实际调度更优。

紧急购电在$235$天、$3673$个10分钟时段发生，日期率为$235/334=70.36\%$，时段率为$3673/(334\times144)=7.637\%$；全期紧急购电量为\SI{235954.103}{kWh}。按全部334天（含零购电日）统计，日紧急购电量的$P_{95}$为\SI{3437.220}{kWh}，即约$95\%$的日期不超过该水平；最大值为\SI{10847.849}{kWh}，出现在6月1日。以最严重的$\lceil0.05\times334\rceil=17$天的平均值计算经验$\mathrm{CVaR}_{0.95}$，结果为\SI{5144.384}{kWh}，用以表征最严重约$5\%$日期的平均补购规模。
'''
section += figure('fig_p3_emergency_risk_v2_new', '评价期日紧急购电量及其尾部风险指标', 'fig:p3_emergency_risk')
section += r'''
图\ref{fig:p3_emergency_risk}中的高值集中于少数日期。与问题二随机规划相比，本方案紧急购电总量下降$8.51\%$，日紧急购电量的经验$\mathrm{CVaR}_{0.95}$下降约$18.00\%$；但紧急购电日数由$205$天增至$235$天。可见本方案减轻了部分大额缺口，却未减少发生补购的日期，风险改善需同时考察频率和规模。

能源利用方面，全期弃光量为\SI{1123187.77}{kWh}，占可用光伏电量的$5.890\%$，即约$94.11\%$的光伏电量得到消纳。按$\sum_t[(1-\eta)c_t+(\eta^{-1}-1)d_t]$计算，储能转换损耗为\SI{1309596.51}{kWh}，占充、放电总吞吐量的$10.50\%$，约相当于总负荷电量的$3.54\%$。相比问题二，弃光量仅下降约$0.47\%$，储能转换损耗则增加约$6.03\%$，说明滚动调整的能源利用改善有限，且伴随更多转换损失。弃光和储能损耗来源不同，后者也可能涉及电网充电，不能将二者相加后统称为光伏浪费。

预测效果采用既有的0:00预测评价结果：每天预测未来$144$个10分钟时段，每个变量共$48096$个预测点。该评价单独初始化融合权重并逐日更新，与实际滚动路径中的日内更新不完全相同，故用于比较预测方法，不能代表全部滚动决策的预测精度。逐点功率MAE先对各时段功率误差取绝对值再平均；日均电量绝对偏离则先将每日功率误差乘$\Delta t$并累加，再取绝对值并对日期平均。前者描述每个预测点的平均偏差，后者描述每日总电量的平均偏差，二者不能直接相互替代。
'''
section += figure('fig_p3_forecast_accuracy_new', '0:00负荷与不同光伏预测的误差比较', 'fig:p3_forecast_accuracy')
section += r'''
图\ref{fig:p3_forecast_accuracy}中，负荷预测的逐点MAE为\SI{152.039}{kW}，相对实况平均功率为$3.293\%$，日均电量绝对偏离为\SI{1523.245}{kWh}。光伏的历史预测、题给预报和融合预测的逐点MAE依次为\SI{163.481}{kW}、\SI{197.491}{kW}和\SI{188.053}{kW}，日均电量绝对偏离依次为\SI{2207.042}{kWh}、\SI{3007.266}{kWh}和\SI{2367.518}{kWh}。融合预测较题给预报的两项误差分别下降$4.78\%$和$21.27\%$，但仍高于历史预测，因而只能认为融合改善了单独使用题给预报的表现，不能认定其预测精度全面占优。

\begingroup
\widowpenalty=10000
按0:00、6:00、12:00、18:00发布时刻，题给光伏预报在各自可用日间时段内的日均逐点MAE依次为\SI{418.426}{kW}、\SI{253.328}{kW}、\SI{171.203}{kW}和\SI{230.080}{kW}。12:00的值最小，但各时刻覆盖的窗口不同，不能据此认定同一预测任务越晚越准，也不能与全天MAE直接比较。
\par\endgroup

综合费用与风险表现，动态融合滚动在所比较的两种单一信息滚动方案之上具有费用优势，并较问题二减轻了紧急购电的尾部规模；其局限是补购日期仍多、储能损耗增加，且费用略高于仅0:00融合决策。因而本次结果支持保留多源信息融合，同时谨慎评估额外滚动调整的收益；是否采用按收益触发的调整机制，仍应由后续回测确认。

'''
updated = original[:start] + section + original[end:]
assert r'\label{eq:p3cost}' in original, 'Verify settlement equation label.'
assert updated[:start] == original[:start]
assert updated[updated.index(r'\section{问题四：'):] == original[end:]
assert r'\resizebox' not in section and r'\scriptsize' not in section
with paper.open('w', encoding='utf-8', newline='\n') as stream:
    stream.write(updated)
print('Updated section 6.3 only:', len(section), 'characters; 4 tables, 5 figures.')
