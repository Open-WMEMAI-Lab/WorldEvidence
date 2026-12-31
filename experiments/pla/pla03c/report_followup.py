"""Generate the report and evaluation coverage from saved outputs."""
import json
from pathlib import Path
import numpy as np
import csv
HERE=Path(__file__).parent
def f(n):return f'{n:.3f}'
def main():
    p=json.loads((HERE/'followup_protocol.json').read_text())
    j=json.loads((HERE/'results'/'analysis.json').read_text())
    epath=HERE/'results'/'endpoint_diagnostic'/'analysis.json'
    d=json.loads(epath.read_text()) if epath.exists() else {'complete_contexts':0,'summary':{}}
    rows=list(csv.DictReader((HERE/'results'/'metrics.csv').open()))
    c=j['coverage'];s=j['summary']
    lines=['# WorldEvidence — PLA-03B follow-up / PLA-03C','Date: 2026-12-16. Executed CPU simulation; internal research stage, not a submission or new method.',
      '## Research question','Can native test-time adaptation improve object-level planning on goals physically attainable in both a stable mechanism and a mechanism reversal, when sampling and prediction failures are separately audited?',
      '## Prior evidence and motivation','Recovered PLA-03B archive: 84/84 condition rows, six held-out contexts, original frozen/AdaJEPA/OpTTA final position errors 64.340/55.752/66.692 px; zero native and object pose successes. Prior original goal selection proved stable reference reachability but not paired reversal reachability. Prior independent state-space memory experiment did not establish transferable mechanism knowledge. Do not pool these results with current different target cohort.',
      '## Protocol and lineage',f'Protocol hash: {j["protocol_sha256"]}. Exact official commits and private checkpoint hash in protocol.json. Prior archive SHA256 verified. All 12 original goal-generation attempts included, accepted 10 (4 T / 6 I), rejected 304303 and 304309 before model evaluation. All accepted reference trajectories replayed with state tolerance 1e-5, stable goal image exact. Selection by largest minimum translation among physically matched stable/reversal scripts makes the cohort deliberately difficult, not representative. Mechanism A mass/inertia baseline damping 0.65; B mass/inertia x3 damping 0.12; stable A-A-A, reversal switches at raw indices 10 and 30. Both variables change together. Native code unmodified, harness reconstructs trusted user checkpoint, simulator cumulative replays and prefix verification. Context is independent unit; branches paired. Same base CEM budget 24 candidates x3 iterations, horizon 5, 6 elites, 4 replans (up to 40 raw actions). High budget 48 candidates/12 elites, other settings fixed, first accepted T/I contexts, not an adequately powered comparison. Nominal search trajectory-step count per replan is 24×3×5=360 at base and 48×3×5=720 at high, excluding evaluator, encoding and training. OpTTA has extra optimism compute; total wall time not matched. Shapes seen within simulator family, no cross-domain generalization claim.',
      '## Coverage',f'{c["completed"]}/{c["expected"]} condition rows verified directly against trajectories, with {len(c["missing"])} missing. Base 100 planned rows (60 native, 40 controls); high 12 native rows. Fixed-menu contexts {c["menu_contexts"]}/10. Exploratory terminal latent diagnostic {d["complete_contexts"]}/10. Missing rows, if any, are listed in results/analysis.json.',
      '## Base and increased budget results','| Budget | Arm | Rows | Mean object error (px) | Object success count | Native success count | Mean CPU wall s |','|---|---|---:|---:|---:|---:|---:|']
    for b,arms in s.items():
      for arm,r in arms.items():
        lines.append(f'| {b} | {arm} | {r["rows"]} | {f(r["mean_error"])} | {r["object_success"]} | {r["native_success"]} | {f(r["mean_wall_s"]) if r["mean_wall_s"] is not None else "—"} |')
    lines+=['## Paired context effect', 'Final position error of method minus frozen, averaged over branches within each fully observed context. Lower is better. 10,000 paired context bootstrap resamples, fixed seed, exploratory unadjusted percentile interval. Small sample, no confirmatory superiority claim.',
      '| Contrast | Paired contexts | Mean delta px | 95% exploratory CI |','|---|---:|---:|---|']
    for arm,r in j['paired'].items():
      n=r['n_contexts']
      lines.append(f'| {arm} − frozen | {n} | {f(r["mean"]) if n else "—"} | {str([round(x,3) for x in r["exploratory_ci95"]]) if n>=2 else "not informative"} |')
    lines+=['## High-budget paired sensitivity','Difference high minus base for exact same seed, branch and arm. Two context pairs maximum; no statistical significance claim.']
    for arm in p['high_budget_arms']:
      z={(r['seed'],r['branch'],r['budget']):float(r['final_object_error_px']) for r in rows if r['arm']==arm}
      eff=[]
      for seed in p['high_budget_seeds']:
        for branch in ['stable','reversal']:
          k=(str(seed),branch)
          if (*k,'base') in z and (*k,'high') in z:eff.append(z[(*k,'high')]-z[(*k,'base')])
      lines.append(f'- {arm}: {len(eff)}/4 matched rows; mean difference {f(np.mean(eff)) if eff else "not available"} px; individual deltas {np.round(eff,3).tolist()}.')
    lines+=['## Fixed action-menu test','A native frozen model ranks identical candidate sequences from the same initial observation. Both regimes share initial observation, hence model scores are not expected to distinguish an unobserved future intervention. Oracle chooses smallest actual object position error. Uniform-random comparator is expected error over the menu (not the same as random-action controls). Regret is chosen error minus minimum achievable error, continuous px. Native staged combined/visual and terminal proprio goal scores have different definitions.',
      '| Score | Rows | Chosen error | Oracle error | Regret | Uniform-random expected error | Mean Spearman |','|---|---:|---:|---:|---:|---:|---:|']
    for arm,r in j['menu_summary'].items():lines.append(f'| {arm} | {r["rows"]} | {f(r["selected_error"])} | {f(r["oracle_error"])} | {f(r["regret"])} | {f(r["random_expected_error"])} | {f(r["mean_spearman"]) if r["mean_spearman"] is not None else "—"} |')
    lines+=['## Exploratory endpoint representation diagnostic','Added after base runs began, not a confirmatory test. Compare native predicted terminal embeddings against frozen-native encodings of actual physically replayed endpoints. Entire 32-candidate trajectory state array replayed and verified. The encoded true post-action observation is privileged, not deployable. Both evaluated using terminal objective rather than staged MPC score. Remaining error may reflect goal representation, metric mismatch (including agent), or other factors. This analysis cannot uniquely identify what the network has learned.',
      '| Objective | Predicted regret px | Actual-observation regret px | Predicted mean Spearman | Actual mean Spearman |','|---|---:|---:|---:|---:|']
    for arm,r in d['summary'].items():
      if 'predicted' in r and 'actual' in r:lines.append(f'| {arm} | {f(r["predicted"]["mean_regret"])} | {f(r["actual"]["mean_regret"])} | {f(r["predicted"]["mean_spearman"]) if r["predicted"]["mean_spearman"] is not None else "—"} | {f(r["actual"]["mean_spearman"]) if r["actual"]["mean_spearman"] is not None else "—"} |')
    lines+=['Branch-specific endpoint audit (mean regret): stable target is itself an observed candidate, so zero actual-score regret on stable branch is partly by construction. Reversal is a stronger check, but goal selection still ensures a close physical match in both branches.']
    for branch in ['stable','reversal']:
      for arm in ['combined','visual','proprio']:
        rr=[r for r in d.get('rows',[]) if r['branch']==branch and r['arm']==arm]
        if rr:
          pred=[r['regret'] for r in rr if r['mode']=='predicted'];act=[r['regret'] for r in rr if r['mode']=='actual']
          lines.append(f'- {branch} / {arm}: predicted {f(np.mean(pred))}, actual {f(np.mean(act))} px, n={len(pred)}; actual minimum-regret count={sum(x<1e-6 for x in act)}.')
    lines+=['## Interpretation boundaries','The goal feasibility control removes one specific confound: no demonstrated script reachability was missing. It does not guarantee CEM can reach it. A planner failure can arise from search, learned dynamics, objective representation, or insufficient evidence. Frozen fixed-menu scoring tests action ranking, not test-time knowledge acquisition. The current intervention is a compound physical shift; isolate mass and damping in follow-up. Native code and a private checkpoint are reproduced, rather than full authors’ paper settings. An independently released learned-memory checkpoint, fully object-centric learned sensory control, matched total compute, diverse mechanisms, novel shape generalization, long-horizon safety/failure recovery, and physical robot validation are still outstanding. No novel mechanism, real-world generality, priority or DMLR acceptance asserted.',
      '## Decision gate','Do not start PLA-07 architecture invention on these results alone. Next: a crossed-evidence, shared-prefix, branching counterfactual test after regime observation, separately factorize mass and damping, independently randomize held-out shape/scene, compare actual adaptation vs shuffled evidence, perform separate goal/representation controls, execute released memory comparator on identical data budget, calibrate power using independent contexts. Then PLA-04 composition, PLA-05 long horizon and PLA-06 real robots. Preserve all failures. DMLR submission requires technically sound and meaningful data-centric contribution with claims supported by evidence.',
      '## Sources','- LeMémoire, recent memory-conditioned JEPA preprint: https://arxiv.org/abs/2611.38780 (not executed; no verified released checkpoint in this audit).','- Cho and Chunara, action-efficient memory augmentation preprint: https://arxiv.org/abs/2612.08301 (not executed; no verified released checkpoint in this audit).','- NEO context: https://www.kaist.ac.kr/site/newsen/html/news/?GotoPage=1&mng_no=65030&mode=V&skey=keyword&sval=NEO (ICML workshop award information).','- AdaJEPA: https://arxiv.org/abs/2606.32026 (preprint).','- OpTTA: https://arxiv.org/abs/2610.35636 (preprint).','- DMLR acceptance criteria: https://data.mlr.press/acceptance-criteria.html','- Native source URLs and revisions in protocol.json.']
    (HERE/'WorldEvidence_PLA03C_Experiment_Report.md').write_text('\n\n'.join(lines[:2])+'\n'+'\n'.join(lines[2:])+'\n')
if __name__=='__main__':main()
