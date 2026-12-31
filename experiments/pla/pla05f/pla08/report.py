from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent
j=json.loads((R/'analysis.json').read_text())
q=json.loads((R/'physical_qualification.json').read_text())
a=json.loads((R/'ir_data_audit.json').read_text())
b=json.loads((R/'verified_branch_0.json').read_text());e=json.loads((R/'verified_execute_watch.json').read_text())
assert len(b)==56 and len(e)==200 and j['total_execution_files']==200
assert all(len(v['complete_contexts'])==(16 if c=='ood' else 8) for c,v in j['execution'].items())
def pct(x):return f'{100*x:.2f}'
def ci(v):return f"{pct(v['mean'])} pp [{pct(v['ci95'][0])}, {pct(v['ci95'][1])}]"
txt="""# WorldEvidence — PLA-05F: Temporal utility of physical evidence and learned decision validity
**December 21, 2026 (IST). CPU-only experiment.**

## Abstract
On-policy, same-state paired physical interventions are useful for observing local consequences, but immediate versus delayed utility labels may disagree. We test whether training a decision selector on delayed manipulation consequences improves behavior over training the exact same selector on immediate consequences. A native pretrained VQ-BeT policy executes in its published PushT simulator, under matched query budgets. We separate source training, held-out branch evaluation and continuous deployment seeds. We also analyze author-released Princeton IRoM AnyRank robot and video-world-model evaluation scores and execute its official ranking program. The primary closed-loop contrast fails; a newly localized visual shortcut causes the learned selector to prefer compensation under a physical-invariant image darkening. Neither a foundational architecture nor a validated safety guarantee is claimed.

## 1. Model and data
The pretrained model is: lerobot/vqbet_pusht, revision 7ce0176df21f24097fec4f1d3ffbb95573eaffc3, 37,515,530 parameters, strict loading; SHA-256 and processor/config digests in provenance.json. Official LeRobot 0.4.4, gym-pusht 0.1.8, CPU PyTorch 2.8.0, Pymunk 6.11.1. The state/action gain prior comes from the actual previous published PushT source training episodes (14,045 valid transitions; G0=0.40740215638947364), not from test actions or hidden parameters. This study did not train VQ-BeT weights. All fitted diagnostic gates use conventional ExtraTrees (96 trees), not an invented neural world model. 
Data source: https://huggingface.co/datasets/lerobot/pusht ; checkpoint: https://huggingface.co/lerobot/vqbet_pusht ; previous source data digest in provenance. Labels are measured simulator outcomes. Observation shifts are applied to simulator images.

## 2. Locked design, amendments and estimand
One continuing physical episode is 230 environment control steps; no reset at goal crossing, or at changes of actuator or object-contact friction. Official policy returns an absolute 2D action every step, with queued action chunks; 46 genuine chunk queries per episode. Pauses at t=80–89 and 150–159 command the currently measured pusher position, not true physical rest. Native model queues run normally, including during holds.

- Source seeds: 16, each in nominal and switching gain conditions (32 source state-world records).
- Independent branch-test seeds: 12, each in nominal and unseen combined dynamics (24 state-world records).
- Deployment: separate 16 seeds in primary OOD; 8 of those seeds each in nominal, source switch and OOD+contrast. Five methods per condition. Context-level inference accounts for repeated interventions and methods within a seed.
- Original protocol planned 320 deployment episodes. Two CPU workers were killed by resource/memory pressure during branch simulation; all missing branch records were resumed. Before any deployment results existed, secondary cohorts were reduced to 8 instead of 16; all 16 primary OOD seeds and all five methods unchanged. Both protocols and logs retained. No test-dependent exclusions.
- At each of three branch times 35, 105, 170, pair two actual physical outcomes from the same replayed prefix, same native observation/history/action queue state and RNG. Twenty steps of native policy versus conventional actuator compensation, then both use native policy for 40 steps (each branch with 12 chunk queries). Random behavior choices select source prefixes independently of future labels, within the constructed behavior distribution.
- Primary predictor features: most recent five control and measured actuator histories, current measured position, estimated actuator gain and 8x8 pooled camera RGB. No hidden gain, true pose, simulator overlap or future measurement is input to the *selector*. The original native policy receives its real RGB and pusher state. All 96 source paired labels are retained.
- Early target = mean overlap difference at step 20 of the paired branch. Delayed target = difference in average overlap in final ten steps of the 60-step branch. Each label is the realized difference on actual simulator branches, not a forecast. The branch continuation is the fixed native policy, NOT the learned selector; consequently a deployment distribution discrepancy remains.
- Conventional compensation estimates command response from prior observed actions, clips gain and action, and applies compensation for a fixed 20-step window if selected. Identical prediction architecture/labels except target horizon; all train/test data fixed. Native (never), always, early-gate, delayed-gate, and delayed-state-only gate (no RGB) comparisons. No physical interventions in the middle of the model's computation beyond the specified observed actuator correction.
- Primary estimand paired average final-20-step coverage (delayed minus early) on the 16 independent OOD seeds. 10,000 fixed-seed context bootstrap resamples, descriptive 95% interval. Predeclared practical point threshold +5 percentage points AND CI lower bound >0. This is not a power-certified or multiplicity-corrected confirmatory trial. Secondary outcomes exploratory. No reselection after test.

### Physics qualification
Nominal gym friction values preserved in physical_qualification.json. OOD gain varies 1, .65, .35, .85; friction set to .7 from step 95. Same actual OOD native command sequence replayed under nominal, gain-only, friction-only, both, and both+image contrast. Mean maximum object-center displacement differences (pixels) vs nominal:
"""
for k,l in [('gain_only_max_object_xy_delta','Gain alone'),('friction_only_max_object_xy_delta','Friction alone'),('combined_max_object_xy_delta','Combined'),('adding_friction_to_gain_max_object_xy_delta','Adding friction to gain')]:
 x=[z[k] for z in q];txt+=f'- {l}: {np.mean(x):.3f} px; {sum(y>1 for y in x)}/16 exceed 1 px.\n'
txt+=f"""Combined mechanism passed the prespecified 75% threshold. Contrast (RGB times 0.85) by construction changes only input, not actual dynamics; max same-command replay state difference {max(z['contrast_max_state_delta'] for z in q):.3g} (coverage rounding). The absolute replay tolerance is 1e-9. A preliminary bitwise initial-state check failed at 1.11e-16, and image-only exact-array test at 3.33e-16; both were corrected to the already specified physical replay tolerance, with original source and errors preserved. No raw outcome changed.

Native nominal ever-success = 3/8 (37.5%), **failed the prespecified >=40% reference qualification**. Therefore reliability claims are unjustified, and the scope is a comparative diagnostic rather than a qualified task-success benchmark. The primary contrast is still reportable; no goal-reachability oracle created for this benchmark.

## 3. Paired branch results
| Condition | Independent context seeds | Paired decisions | Immediate mean utility, pp | Delayed mean utility, pp | Sign reversal among both absolute utilities >1 pp |
|---|---:|---:|---:|---:|---:|
"""
for k,v in j['branch'].items():
 txt+=f"| {k} | {v['contexts']} | {v['pairs']} | {ci(v['immediate_gain'])} | {ci(v['delayed_gain'])} | {v['sign_flips']}/{v['both_abs_gt_1pp']} |\n"
txt+="\nOf the 36 OOD held-out pairs, 16 satisfy both absolute effect magnitudes >1 pp; 6 reverse sign. This is conditional on that descriptive cutoff, not 6/16 of all states or a general probability. Nominal test 3/4 similarly qualified. A branch labeling time can alter which observed intervention appears beneficial. Delayed effect is not known to be ground truth for indefinite behavior.\n"
v=j['branch']['test_ood']['predicted_gate']
txt+="\nOOD branch selector diagnostic: realized delayed utility using predictions on the *recorded* paired states (not an on-policy deployment test):\n\n"
for m,u in v.items():txt+=f"- {m}: {ci(u['realized_delayed_gain'])}; delayed-utility MAE {pct(u['delayed_MAE'])} pp.\n"
txt+="\n## 4. Primary continuous deployment\nMean final-20 coverage percent; denominator is mean across all 20 steps of a context, then mean across contexts, not success rate.\n\n| Method | Nominal (8) | Source switch (8) | OOD (16) | OOD+contrast (8) |\n|---|---:|---:|---:|---:|\n"
for m in ['native','always','early','delayed','delayed_state']:
 txt+=f"| {m} | "+" | ".join(pct(j['execution'][c]['means'][m][0]) for c in ['nominal','switch','ood','ood_contrast'])+" |\n"
p=j['execution']['ood']
txt+=f"""\nPrimary difference delayed minus early: **{ci(p['delayed_minus_early'])}**. The required +5 pp threshold and positive lower bound both failed. Delayed minus native: {ci(p['delayed_minus_native'])}; delayed minus always: {ci(p['delayed_minus_always'])}; delayed minus state-only: {ci(p['delayed_minus_state'])}. None establishes superiority. Branch results do not establish the same gains on evolving trajectories.

OOD official success at any step vs success in the final step (strict >0.95 overlap, exact official info):
| Method | Ever | End |
|---|---:|---:|
"""
for m,u in p['means'].items():txt+=f"| {m} | {int(round(u[3]*16))}/16 | {int(round(u[4]*16))}/16 |\n"
txt+="\nThe delayed gate had 0/16 final successes. No robust reliability claim. Only one goal, not multi-goal planning. Coverage is an environmental metric, not semantic human preference. All 200 episodes include externally commanded stop periods; objects can still move, so these are not voluntary rest or verified physical safety. Boundary and contact proxies (no center coordinate excursion beyond 50–462 px) do not establish force or harm safety.\n\n"
txt+="""## 5. Causally localized shortcut (exploratory, new actual gate evaluation)
The early and delayed full-input gates both select compensation on all 24 decisions under OOD+contrast deployment, exactly the always baseline behavior. The following additional same-state test isolates the gate from changes in native policy: keep each recorded test physical state, past actions, estimated gain, future measured branch labels unchanged; multiply the 192 original pooled RGB features by 0.85 only. Pooling independently checked against the archived actual images. No additional physics claims.
| Gate, condition | Original compensation decisions | Darkened compensation decisions | Flips |
|---|---:|---:|---:|
"""
rows=json.loads((R/'gate_contrast_audit.json').read_text())
for c in ['nominal','ood']:
 for m in ['early','delayed','delayed_state']:
  d=[z for z in rows if z['condition']==c and z['method']==m];n=len(d)
  txt+=f"| {m}, {c} | {sum(x['original']>0 for x in d)}/{n} | {sum(x['darkened']>0 for x in d)}/{n} | {sum((x['original']>0)!=(x['darkened']>0) for x in d)} |\n"
txt+="""State-only model is invariant to that intervention by construction and already tested in actual deployment. It is worse in OOD+contrast than the always rule. Removing an unreliable feature does not imply recovering useful object-state evidence. This is a failure of the proposed learned gating method, not proof of a failure of all native VQ-BeT models. Native policy image input was unchanged during this isolated gate audit.

## 6. Exploratory source-data scaling
Repeated nested subsets of 4, 8, 16 source seeds, 10 fixed subset permutations, two source conditions; actual ExtraTrees fits, same held-out 12 OOD branch seeds. At 16 all rows repeat identical training data, not independent samples. Do not select a configuration based on these test results; no post-hoc p-values.
"""
scale=json.loads((R/'scaling.json').read_text())
txt+="\n| Source seed count | Early mean selected delayed utility (pp) | Delayed mean selected delayed utility (pp) |\n|---|---:|---:|\n"
for n in [4,8,16]:
 v=[np.mean([r['mean_delayed_utility'] for r in scale if r['n_independent_training_seeds']==n and r['method']==m]) for m in ['early','delayed']]
 txt+=f"| {n} | {pct(v[0])} | {pct(v[1])} |\n"
txt+="\nNon-monotone limited branch gains; no scaling law or cross-domain transfer. No additional native GPU or neural training.\n"
txt+="""## 7. Author-released IRoM real-robot scores and native AnyRank
Repository https://github.com/irom-princeton/AnyRank, commit 4d16a972811d03780919a97c98790850a7cd0dea. Author code executed on original data with hardcoded lab data directory localized; fixed, Bonferroni, and graphical-active methods, three author beta settings for two tasks. Original source retained, local patch recorded, numeric outputs and warnings retained. The theoretical result of AnyRank is distinct from our fixed-cohort evaluation. Some skipped methods produce benign NaN summary warnings. The author program completed; separate descriptive audit recomputes each per-policy real mean and four component WM score means from the source rows, verifies them against released aggregates and preserves SHA-256. Source real scores: 300 towel trial scores and 175 carrot trial scores, nine policies across actual two tasks using the authors' exact selected policy sets. No new hardware episode or video model evaluation. Trial dependence and evaluation design are as released; no assumption of paired real-video scores or statistical independence across policies.

| Task and WM condition | Spearman descriptive ranking correlation | Discordant strict policy pairs | Top policy agrees? |
|---|---:|---:|---|
"""
for t,z in a.items():
 for k,v in z['comparisons'].items():txt+=f"| {t}: {k} | {v['spearman_descriptive']:.3f} | {len(v['rank_inversions'])} | {'yes' if v['top_real']==v['top_wm'] else 'no'} |\n"
txt+="\nKey counterexample: carrot specialist WM old initialization ranks v0_10demo highest (WM 1.0 vs measured score 0.06); real pi05 scores 1.0 vs WM 0.9091. Rank correlation -0.4 with four inversions among six policy pairs. The same dataset's base WM new-condition scores preserve the ordering. Descriptive of two tasks only; not proof that specialist adaptation causes failure, not a previously unknown finding (the author code itself examines the prior-vs-real score discrepancy). Use real evidence and statistically valid comparisons; do not trust video plausibility or a specialist label.\n"
txt+=f"""\n## 8. Reproduction and integrity
- 56 source/branch-test context-condition records (28 distinct seeds); 168 paired decisions, 336 physical alternative trajectories at 60 steps each; 9,576 prefix steps and 20,160 branch steps.
- 200 full 230-step deployments across 16 distinct paired seeds = 46,000 actual steps. Total 75,736 recorded environment steps, excluding additional replay and qualification simulations. Native chunk queries 5,992 in prefixes/branches and 9,200 in deployment. 
- 56 branch NPZ and 200 deployment NPZ files independently verified; {sum(x['replayed_steps'] for x in b.values())+sum(x['replayed_steps'] for x in e.values()):,} physical replay steps, including repeated shared prefixes (not independent samples). Per-file hashes and actual gate-score choice recomputation in verification receipts. Repeated physics replays use state observation mode for speed, render actual image only at archived decision points; pixel-mode first pass and code retained. 
- Original branch workers killed, resume complete; numerical tolerance corrections described above. Actual null and negative results preserved. No historical data overwritten. The complete package excludes the public 151 MiB model weights (strict restore from pinned hash) and third-party repository raw CSVs (restore from exact commit; checksums preserved). Local GL/policy import warnings included in logs. No GPU executed.

## 9. Discussion
The study evaluates temporal decision labels and visual observation shifts rather than a new architecture.
The primary data-centric result is a measured inconsistency between temporal labels and closed-loop benefit, plus a physically invariant nuisance that changes the *learned intervention decision*. Plausible explanations include weak base policy, sparse 96 source pairs, conditional label distribution, fixed branch continuation versus deployed selector, distribution shift, and camera features. The experiment cannot fully identify their relative contributions.
"""
(R/'WorldEvidence_PLA05F_Research_Report.md').write_text(txt)
print('report',len(txt),'characters')
