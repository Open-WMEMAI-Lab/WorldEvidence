"""Generate the consolidated table from pinned WorldEvidence archival result JSONs."""
from pathlib import Path
import hashlib, json
D = Path(__file__).resolve().parent
P = D.parent.parent
receipt=json.loads((D/'INPUTS.json').read_text())
def get(name):
    f=D/(name+'.json'); assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt[name]['sha256'], name
    return json.loads(f.read_text())
def arrow(a,b,frmt='.3f',suffix=''):
    return f'{a:{frmt}}'+r'$\to$'+f'{b:{frmt}}'+suffix
def line(*values): return r'\newline '.join(values)
def row(model, *cells): return model+' & '+' & '.join(cells)+r'\\'
def pair_two(model,method='latent'):
    m=get('tworoom_'+model.lower())['methods']; a=m['native_'+method];b=m['observed_gain_'+method]
    assert a['success_count_lt16px']==b['success_count_lt16px']==0
    return arrow(a['regret_source_units'],b['regret_source_units'])
def pair_reach(model):
    m=get('reacher_'+model.lower())[model]
    assert m['native']['success_count']==m['gain']['success_count']==0
    return arrow(m['native']['regret_rad'],m['gain']['regret_rad'])
def intact(domain):
    m=get(domain+'_intact')['methods'];key='final_goal_error_px' if domain=='tworoom' else 'final_qpos_error_rad'
    return arrow(m['native_direct'][key],m['observed_gain'][key])
def lol(domain):
    m=get(domain+'_lol')['metrics']; k='mean_final_px' if domain=='tworoom' else 'mean_final_rad';c='compound_glass_' if domain=='tworoom' else '2.0x_'
    return arrow(m[c+'low_level_only'][k],m[c+'native_hierarchy'][k])
def reachq():
    m=get('reacher_lewm_q')['methods'];return arrow(m['native_endpoint']['mean_terminal_qpos_error_rad'],m['observed_gain']['mean_terminal_qpos_error_rad'])
go=get('tworoom_golewm')['metrics']
cube=get('cube_golewm')['metrics']; cr=cube['slot_readout'];cp=cube['pair_residual'] if 'pair_residual' in cube else cube['paired_residual']
push=get('pusht_vqbet')['execution']['ood']; bm=push['means']['native']; dm=push['means']['delayed']; assert len(push['complete_contexts'])==16
route=get('tworoom_routes')['metrics']; re=get('reacher_control')['methods'];cu=get('cube_control')['groups'];pu=get('pusht_integrity')['methods']
dash=r'\textemdash'
rows=[
row(r'\textbf{LeWM}\newline gain',line('R '+pair_two('LeWM'),r'$n=8$; 0/8 both'),line('R '+pair_reach('LeWM'),r'$n=12$; 0/12 both','E '+reachq(),r'$n=8$; 0/8 both'),dash,dash),
row(r'\textbf{GAWM}\newline gain',line('R '+pair_two('GAWM'), 'State '+pair_two('GAWM','author_state'),r'$n=8$; 0/8 both'),line('R '+pair_reach('GAWM'),r'$n=12$; 0/12 both',f"State {get('reacher_gawm_state')['author_state_cost']['regret_rad']:.3f}*",),dash,dash),
row(r'\textbf{GOLeWM}\newline history / gain',line('Slot '+arrow(go['slot_latest']['mean_regret'],go['slot_history']['mean_regret']),'Global '+arrow(go['global_history']['mean_regret'],go['global_gain']['mean_regret']),r'$n=8$; 0/8 both'),dash,line('D '+arrow(cr['accuracy']*100,cp['accuracy']*100,'.2f',r'\%'),'NRE '+arrow(cr['nre'],cp['nre']),r'$n=32$ pairs'),dash),
row(r'\textbf{INTACT-JEPA}\newline gain',line('E '+intact('tworoom'),r'$n=4$; 0/4 both'),line('E '+intact('reacher'),r'$n=8$; 0/8 both'),dash,dash),
row(r'\textbf{LoL-WM}\newline hierarchy',line('E '+lol('tworoom'),r'$n=2$; 0/2 both'),line('E '+lol('reacher'),r'$n=1$; 0/1 both'),dash,dash),
r'\midrule',
r'\multicolumn{5}{l}{\textit{Separate policy, state-feedback and interface diagnostics}}\\',
row(r'\textbf{VQ-BeT}\newline delayed selector',dash,dash,dash,line('Overlap '+arrow(bm[0]*100,dm[0]*100,'.2f',r'\%'),f'Final {round(bm[4]*16)}/16'+r'$\to$'+f'{round(dm[4]*16)}/16')),
r'\rowcolor{resulttint} '+row(r'\textbf{State feedback}\newline retained recovery',line(f"S {route['direct']['first_hit']}/50"+r'$\to$'+f"{route['memory']['first_hit']}/50",'E '+arrow(route['direct']['mean_terminal_px'],route['memory']['mean_terminal_px'],'.2f')),line(f"S {re['direct']['ever_success_count']}/50"+r'$\to$'+f"{re['stall_reverse']['ever_success_count']}/50",'E '+arrow(re['direct']['final_qpos_error_rad'],re['stall_reverse']['final_qpos_error_rad'])),line(f"S {cu['wall_direct']['success']}/50"+r'$\to$'+f"{cu['wall_detour']['success']}/50",'E '+arrow(cu['wall_direct']['mean_terminal_distance_mm'],cu['wall_detour']['mean_terminal_distance_mm'],'.2f')+' mm'),line('Refresh only','E '+arrow(pu['original']['mean_hit_xy_error_px'],pu['refreshed']['mean_hit_xy_error_px'])+' px',r'$n=1149$ events'))]
header=r'''\begin{table}[H]
\centering
\caption{\textbf{Cross-backbone evaluations across four source environments.} All entries derive from WorldEvidence executions of released model weights or the separately identified state-feedback and interface controls. Arrows denote the baseline and matched intervention (not change over time). R: finite-menu regret; E: terminal position error except PushT numerical observation discrepancy; D: future discrimination; NRE: normalized response error; S: first-hit or ever-success count. Lower R/E/NRE is better; higher D/S is better. \textemdash{} indicates no native checkpoint experiment in the archive.}
\label{tab:checkpoint_matrix}
\setlength{\tabcolsep}{2.5pt}
\renewcommand{\arraystretch}{1.20}
\footnotesize
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{.94in} >{\raggedright\arraybackslash}p{1.16in} >{\raggedright\arraybackslash}p{1.16in} >{\raggedright\arraybackslash}p{1.02in} >{\raggedright\arraybackslash}p{.9in}@{}}
\toprule
\textbf{Backbone / change} & \textbf{TwoRoom (px)}\newline Compound glass & \textbf{Reacher (rad)}\newline $2\times$ damping & \textbf{Cube}\newline ContextWorld pairs & \textbf{PushT}\newline Shift / barrier \\
\midrule
'''
footer=r'''\bottomrule
\end{tabular}
\par\vspace{3pt}
\begin{minipage}{\linewidth}\footnotesize
TwoRoom and Reacher R use independently executed 25-candidate menus, with 8 and 12 source contexts; no candidate meets the respective 16-px/0.15-rad goal threshold. GOLeWM TwoRoom slot values use latest versus history; global values use history versus gain. Cube GOLeWM uses a fitted slot readout versus paired residual (64 held-out branches, not planning). INTACT uses native Direct versus gain with 100 commands per case; LoL-WM uses low-level only versus hierarchy with the same physical budget but additional macro compute. Reacher LeWM E is the separate budget-limited IDM selector. *GAWM Reacher author-state cost is exploratory. VQ-BeT is a different released policy, evaluated on 16 shifted contexts; overlap is the final-20-step mean. Bottom row: 50 source cases per task with privileged observations, different task-specific controllers and budgets; Reacher uses the invisible-arc suite, Cube the invisible-wall suite (not ContextWorld). PushT refresh is an observation integrity diagnostic, not control or success. No pooled ranking is defined.
\end{minipage}
\end{table}
'''
(P/'sections/checkpoint_matrix.tex').write_text(header+'\n'.join(rows)+'\n'+footer)
