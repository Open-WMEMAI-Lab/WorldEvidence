"""Generate a compact result table from verified matched-context aggregates."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path(__file__).parent/'run');a=p.parse_args()
r=json.loads((a.out/'results.json').read_text());q=json.loads((a.out/'posterior_results.json').read_text())
cohorts=['ID','cue_shift','parameter_ood','tether_ood','compound_ood']
names=['Markov H1','Markov H10','Markov H10 (risk-free)','Neural cue tracking','Neural cue H10','Neural posterior tracking']
arms=['markov_h1','markov_h10','markov_h10_riskfree','neural_cue_tracker','neural_cue_h10','neural_posterior_tracker']
rows=[]
for arm in arms:
    v=[]
    for c in cohorts:
        if arm=='neural_posterior_tracker':
            assert q['cohorts'][c]['episodes']==12
            s,whole,risk,*_=q['cohorts'][c]['posterior']
        else:
            d=r['cohorts'][c][arm];assert d['episodes']==12;s=d['safe_stage'];risk=d['risk_any']
        v.append((100*s,100*risk))
    rows.append(v)
best=[max(row[col][0] for row in rows) for col in range(5)]
s=['\\begin{table}[t]','\\centering','\\caption{\\textbf{Planning depth and cue association in continuous control.} Safe-stage completion / episodes with any measured microstep constraint violation (\\%) across 12 matched eight-stage contexts in each condition. All controls use the same finite action menu and goal and pause schedules. Bold denotes the highest safe-stage completion within the displayed learned rows.}','\\label{tab:pla05a_depth_controls}','\\small','\\begin{tabular}{lccccc}','\\toprule','Approach & ID & Cue reversal & Parameter OOD & Tether OOD & Compound OOD \\\\','\\midrule']
for n,v in zip(names,rows):
    cells=[]
    for j,(stage,risk) in enumerate(v):
        first=f'{stage:.1f}'
        if abs(stage-best[j])<1e-8:first='\\textbf{'+first+'}'
        cells.append(first+f' / {risk:.1f}')
    s.append(n+' & '+' & '.join(cells)+r' \\')
s+=['\\bottomrule','\\end{tabular}','\\end{table}']
(a.out/'table_depth.tex').write_text('\n'.join(s)+'\n');print('\n'.join(s))
