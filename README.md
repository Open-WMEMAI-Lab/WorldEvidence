<h1 align="center">WorldEvidence</h1>
<h3 align="center">From Physical Experience to Decisions with World Models</h3>

<p align="center">Riya Basak</p>

<p align="justify">
<b>Abstract:</b> When does physical experience help a robot plan? A world model can predict the consequences of an action, but the ability to make accurate predictions does not necessarily imply the ability to choose the right action. This paper introduces <b>WorldEvidence</b>, an experimental framework for studying what a robot learns from physical interaction and how this information affects its decisions. The experiments address physical observability, action–outcome correspondence, evidence acquisition, candidate ranking, and execution. Given a fixed interaction budget, the order in which identical force commands are applied affects native decision regret. In the presence of a tether, collecting evidence during settling after motion increases safe goal selection from 46.09% to 74.22%, whereas interleaving is more effective in the absence of the tether. Controlled interventions reduce finite-menu regret from 1.740 to 0.106 mm and increase PushT completion in the presence of an invisible obstacle from 8% to 44%. With the same prediction budget, evaluating the subsequent hold in advance increases completion of all eight goals from 0/32 to 23/32 under parameter shift. Under compound shift, an adaptive velocity guard increases completion from 4/40 to 14/40, with no observed violations. On the published Reacher-hard task with doubled damping, the hold objective reduces terminal error from 4.99 to 3.08 mm. These experiments show that the usefulness of physical evidence depends on the mechanism that governs the interaction. A more accurate prediction does not necessarily lead to an action whose execution satisfies the task constraints.
</p>

<p align="center">
  <b>[ <a href="https://www.researchsquare.com/article/rs-12242340/v1">Paper</a> | <a href="https://huggingface.co/datasets/AnnyaaB/WorldEvidence-release">Data &amp; Checkpoints</a> | <a href="#experiments">Experiments</a> | <a href="results/">Results</a> ]</b>
</p>

<br>

<p align="center">
  <a href="assets/comparison.mp4"><img src="assets/comparison.gif" width="90%" alt="WorldEvidence experiments in PushT, OGBench Cube, Reacher, TwoRoom and DROID"></a>
</p>

## Using the code

**Installation:**

Python 3.11.14 for FetchPush; the [environment profiles](config/env/) specify dependencies for the other experiments.

```bash
git clone https://github.com/Open-WMEMAI-Lab/WorldEvidence.git
cd WorldEvidence
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python eval.py verify
python eval.py verify-results
python prepare.py --output runs/reproduction
```

For Kaggle, use the [FetchPush notebook](config/notebooks/physical_evidence.ipynb).

## Data

<div align="center">

| Dataset | Evaluation |
|:---:|:---:|
| [PreplayWM-OOD](https://huggingface.co/datasets/Zihan-Zoe/PreplayWM-OOD) | PushT, Reacher, OGBench Cube, TwoRoom |
| [ContextWorld](https://huggingface.co/datasets/ag6666/ContextWorld) | Paired physical interactions |
| [LIBERO-CF64k](https://huggingface.co/datasets/OpenWAM-Stanford/LIBERO-CF64k) | Counterfactual replay |
| [TriFinger](https://github.com/rr-learning/trifinger_rl_datasets/tree/f23729f90634f570d7c3dfc2fba5d8c0e838cf44) | Pushing and lifting |
| [DROID](https://huggingface.co/datasets/lerobot/droid_100/tree/16cf0ac8bcd61bcf7362ea4894d49a462c1b6bab) | Robot interaction |
| [LeRobot PushT](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) | Native policy evaluation |
| [Mobile ALOHA](https://huggingface.co/datasets/lerobot/aloha_mobile_cabinet/tree/4a8678a8ea4ea78891eada9babc1138eac01018f) | State and camera views |

</div>

The [dataset manifest](data/manifest.json) lists the dataset revisions and download sources. [PreplayWM task suites](data/preplaywm/manifest.json) include all 13 OOD specifications. The [LeWM collection](https://huggingface.co/collections/quentinll/lewm) provides datasets and pretrained checkpoints. For checkpoints listed in the dataset manifest, download the pinned publisher files and verify their checksums:

```bash
python scripts/data/checkpoints.py --model 'LeWM PushT'
python scripts/data/checkpoints.py --model 'LeWM PushT' --verify-only
```

Run `python scripts/data/checkpoints.py --help` to list the available models. The `--model all` option downloads all listed checkpoint groups.

For PLA05D–F, download the pinned PushT source files and released policy assets directly. The model profiles include their original processor and tokenizer files.

```bash
python scripts/data/pusht.py
python scripts/data/checkpoints.py --model "VQ-BeT PushT" --output runs/reproduction/experiments/pla05d
python scripts/data/checkpoints.py --model "LeWM PushT" --output runs/reproduction/experiments/pla05d --directory lewm_ckpt
```

For a compact PLA05D–F archive, restore its publisher files with `python scripts/data/restore_policy_assets.py --directory PATH_TO_EXTRACTED_STUDY`.

For PLA05E/F, target the restored experiment’s `pla06` (VQ-BeT) or `pla07` (ACT, SmolVLA and SmolVLM2 architecture) directories. Run `python eval.py plan PLA05E` for the original CPU protocol. The [CPU inference lock](config/env/pusht-policy-cpu.txt) uses Python 3.12.16. Install the exact pinned packages with `pip install --no-deps -r config/env/pusht-policy-cpu.txt`. SmolVLA uses the separate [overlay](config/env/smolvla-overlay.txt), installed with `pip install --no-deps --target runs/smolvla-env -r config/env/smolvla-overlay.txt`; add that directory to `PYTHONPATH` for its original CPU evaluation.

```bash
python eval.py verify-data
```

For the released AdaJEPA PushObj checkpoint and evaluation targets used in the supporting studies:

```bash
python scripts/data/pushobj.py --output runs/pushobj
```

The [WorldEvidence data release](https://huggingface.co/datasets/AnnyaaB/WorldEvidence-release/tree/e08490a0a56f8e1f326645cf6c21e3477773568a) contains 42 study packages (6.69 GB). Download only the archives needed for a study:

```bash
python scripts/data/study_archives.py --id PLA05Q --output runs/downloads
python eval.py collect-archives runs/downloads --id PLA05Q --output runs/archives
python eval.py archives runs/archives --id PLA05Q
```

Use `--id all` to download the full collection. Archive checks use SHA-256. Set `--id` to the study of interest, or omit it to check the numerical archive inventory. Saved media, duplicate checkpoint bundles, publisher-derived caches and verification receipts are optional; add `--include-auxiliary` to verify them separately. TriFinger windows and Mobile ALOHA features are regenerated from the pinned datasets using the commands below. The V15 numerical summaries are provided in [results/development/v15](results/development/v15/). Consult the study catalog for the required inputs.

<details>
<summary>TriFinger (V9–V12)</summary>

The [TriFinger dataset repository](https://github.com/rr-learning/trifinger_rl_datasets/tree/f23729f90634f570d7c3dfc2fba5d8c0e838cf44) lists the six non-image dataset variants used in these studies. Use a separate Python 3.11 environment. Download the pinned publisher datasets before preparing the study windows. The six downloads total 6.86 GB; allow at least 8.06 GB for raw data during assembly, plus space for the environment, prepared windows and results. Use `--study V9` (or another study ID) to download only that study's inputs.

```bash
(
python3.11 -m venv .venv-trifinger
source .venv-trifinger/bin/activate
pip install -r config/env/trifinger.txt
python scripts/data/trifinger.py --study all
cd runs/reproduction

# V9 and V10: mixed Push and Lift
python -m worldevidence.real_v9 --stage prepare --source data/trifinger/push-mixed --data runs/v09/data
python -m worldevidence.real_v9 --stage evaluate --data runs/v09/data --out runs/v09/eval --limit 5
python -m worldevidence.real_v10 --stage prepare --source data/trifinger/lift-mixed --out runs/v10/data
python -m worldevidence.real_v10 --stage evaluate --push runs/v09/data --lift runs/v10/data --out runs/v10/eval --limit 10

# V11: Lift weak/expert and smooth-expert
for cohort in weak-n-expert smooth-expert; do
  python -m worldevidence.real_v11 --stage prepare --cohort "$cohort" --source "data/trifinger/lift-$cohort" --out "runs/v11/$cohort"
done
python -m worldevidence.real_v11 --stage evaluate --weak runs/v11/weak-n-expert --smooth runs/v11/smooth-expert --out runs/v11/eval --limit 100

# V12: expert Push and Lift
for task in push lift; do
  python -m worldevidence.real_v12 --stage prepare --task "$task" --source "data/trifinger/$task-expert" --out "runs/v12/$task"
done
python -m worldevidence.real_v12 --stage evaluate --push runs/v12/push --lift runs/v12/lift --out runs/v12/eval --limit 100
)
```

The module names above refer to the workspace generated by `prepare.py`. See the [recorded results](results/development/) for comparison.

</details>

<details>
<summary>ContextWorld and LIBERO preparation</summary>

<a id="contextworld-and-libero-preparation"></a>

Download ContextWorld from its pinned publisher revision.

```bash
(
python3.11 -m venv .venv-contextworld
source .venv-contextworld/bin/activate
python scripts/data/contextworld_source.py
cd runs/reproduction
python -m pip install -r experiments/pla05i/requirements.txt
for split in training development test; do
  python experiments/pla05i/fetch.py --split "$split" --tasks contact_friction,action_strength,motion_damping
done
)
```

For PLA05G, use a fresh Linux CPU workspace with Python 3.12.16, [`config/env/libero.txt`](config/env/libero.txt), and the pinned LIBERO simulator (requires `uv`, `curl` and `unzip`). The downloader retrieves the 90 selected segments, 30 contexts and exact source metadata directly from [LIBERO-CF64k](https://huggingface.co/datasets/OpenWAM-Stanford/LIBERO-CF64k/tree/c1f915a37d868dbb008d13b5621a38ec8c2eb373).

```bash
(
set -e
python prepare.py --output runs/libero
uv venv --python 3.12.16 .venv-libero
uv pip install --python .venv-libero/bin/python --index-strategy unsafe-best-match -r config/env/libero.txt
source .venv-libero/bin/activate
python scripts/data/libero_source.py \
  --output runs/libero/experiments/pla05g/data \
  --metadata-output runs/libero/experiments/pla05g/source
cd runs/libero/experiments/pla05g
mkdir -p native results
curl -fL --retry 2 \
  https://codeload.github.com/Lifelong-Robot-Learning/LIBERO/zip/8f1084e3132a39270c3a13ebe37270a43ece2a01 \
  -o native/libero.zip
echo '53b6776952c61959f75ac9a9e413f0cd383ab7a9b98f24a899e50b61ec315fb6  native/libero.zip' | sha256sum -c -
unzip -q native/libero.zip -d native
mv native/LIBERO-8f1084e3132a39270c3a13ebe37270a43ece2a01 native/LIBERO
python configure_native.py
python audit_source.py
python native_replay.py
python native_replay.py --refresh
python restore_diagnostic.py
python learn_ablation.py
python decision_diagnostic.py
python verify_analysis.py
python verify_checkpoints.py
)
```

For PLA05G/H and PLA05L–P, use `python scripts/data/restore_study_assets.py --directory PATH_TO_EXTRACTED_STUDY` to recover their pinned publisher inputs. Use `--verify-only` with the same downloader paths to check existing inputs. For the original-label learning comparison, the recorded replay arrays are available through the PLA05G result archive in the study catalog; the fresh simulator-to-learning sequence above takes its labels from the regenerated replays.

</details>

## Experiments

The [study configurations](config/eval/studies.json) index all 48 studies, including their source, environment, inputs and results.

| Study ID | Evaluation |
|:---|:---|
| `V1`, `V2` | Initial evidence and calibration |
| `V3`, `V4`, `V5`, `V6`, `V7`, `V8` | Reset-matched learning, live interaction and visual prediction |
| `V9`, `V10`, `V11`, `V12` | Recorded physical acquisition and sensor evidence |
| `V13`, `V14`, `V15` | Sequential goals, decision history and ALOHA |
| `PLA01`, `PLA02` | Evidence correspondence and retention |
| `PLA03A`, `PLA03B`, `PLA03C`, `PLA03D`, `PLA03E` | Physical readout and paired interventions |
| `PLA04A`, `PLA04B`, `PLA04C`, `PLA04D`, `PLA04E` | Native planning, reachability and physical identification |
| `PLA05A`, `PLA05B`, `PLA05C`, `PLA05D`, `PLA05E`, `PLA05F`, `PLA05G` | Sequential control, recovery and policy adaptation |
| `PLA05H`, `PLA05I`, `PLA05J`, `PLA05K`, `PLA05L`, `PLA05M`, `PLA05N`, `PLA05O`, `PLA05P` | Paired outcomes, appearance, memory and sequential control |
| `PLA05Q`, `PLA05R`, `PLA05S` | Physical OOD and published checkpoint evaluations |
| `DECISION_EVIDENCE`, `CONFIRMATORY` | Supporting studies |

Use the study ID to select an experiment. For example, to reproduce V8 or PLA05R:

```bash
python eval.py list
python eval.py plan V8
python eval.py plan PLA05R
```

`plan` prints the required environment, data preparation and training or evaluation commands. Execute those commands in the specified working directory. For studies using packaged inputs, download and verify the corresponding archives as described in [Data](#data). Use `python eval.py plan V8 --json` for the machine-readable plan.

The [development experiments](experiments/development/), [PLA experiments](experiments/pla/) and [supporting studies](experiments/supporting/) are organized by study ID. PLA05J/K share an implementation. `prepare.py` restores the executable study layout. Saved numerical results can be inspected separately using `python eval.py results V8` or `python eval.py results PLA05R`.

For the initial FetchPush experiment:

```bash
python eval.py fetch --contexts 12 --output runs/fetch
```

For the V2 calibration, use the archived V2 implementation rather than the later shared calibration module.

```bash
cp experiments/development/v02/calibration_v2.py runs/reproduction/worldevidence/calibrate_v2.py
(
cd runs/reproduction
python -m worldevidence.calibrate_v2 --out runs/v02
)
```

### Training

V3 uses the recorded CUDA 13.0 training environment (PyTorch 2.11.0 and NumPy 2.1.3). Generate the simulator benchmark using the root environment, then use a separate compatible NVIDIA GPU environment for training.

```bash
(
cd runs/reproduction
python -m worldevidence.benchmark --out runs/benchmark
)
```

The frozen V3 benchmark archive indexed in the study configuration can also be extracted to `runs/reproduction/runs/benchmark` in place of regenerating the benchmark. Use the recorded data-manifest checksum for the training input.

Then from the repository root:

```bash
(
python3.11 -m venv .venv-v03
source .venv-v03/bin/activate
pip install -r config/env/v03.txt
cd runs/reproduction
python -m worldevidence.learn --data runs/benchmark --out runs/learn --device cuda
)
```

<details>
<summary>V4: Frozen-model evaluation</summary>

192 simulator contexts (32 per cohort), 4 worlds per context, 33 candidate plans and a 72-step horizon; six frozen V3 checkpoints. The paired analysis uses 5,000 context-bootstrap draws. The information-channel ablation uses 2, 8 and 32 mm position quantization, with or without the recorded action log.

Use the three V4 input archives from the study catalog (the V3 reference trajectories, six V3 checkpoints, and V4 confirmatory trajectories). Place them in `runs/archives`.

```bash
(
set -e
python eval.py archives runs/archives --id V4
python3.11 -m venv .venv-v04
source .venv-v04/bin/activate
pip install -r config/env/v04.txt
python -m zipfile -e runs/archives/worldevidence-frozen-v3.zip runs/reproduction/runs/v04/reference
python -m zipfile -e runs/archives/worldevidence-confirm-v4.zip runs/reproduction/runs/v04/data
python -m zipfile -e runs/archives/worldevidence-learned-v3.zip runs/reproduction/runs/v04/learned
cd runs/reproduction
python -m worldevidence.confirm_eval --reference runs/v04/reference --data runs/v04/data --learned runs/v04/learned --out runs/v04/eval --device cpu
python -m worldevidence.audit_confirm_eval --data runs/v04/data --out runs/v04/eval
)
```

The evaluator uses six frozen checkpoints across 192 contexts in six cohorts. The audit checks the 580,608 neural and 18,432 empirical evaluation records and recomputes the primary summaries.

</details>

<details>
<summary>V7: Visual prediction</summary>

V7 takes the original V6 physical and RGB trajectories, training six visual models (one- and three-frame contexts, three seeds, eight epochs). Use the pinned CUDA environment on an NVIDIA T4.

```bash
(
set -e
python eval.py archives runs/archives --id V7
python3.11 -m venv .venv-v07
source .venv-v07/bin/activate
pip install -r config/env/v07.txt
python -m zipfile -e runs/archives/worldevidence-continuous-v6.zip runs/reproduction/runs/v07/physical
python -m zipfile -e runs/archives/worldevidence-continuous-v6-rgb.zip runs/reproduction/runs/v07/rgb
cd runs/reproduction
git clone https://github.com/lucas-maes/le-wm.git runs/v07/le-wm
git -C runs/v07/le-wm checkout 8edfeb336732b5f3ce7b8b210d0ba370a09e2cac
python -m worldevidence.visual_dynamics --stage prepare --data runs/v07/data --physical runs/v07/physical --rgb runs/v07/rgb
echo '7cbed075766c1c1943156c9b9366a3bacba2dd0e486613aefc997f7c58817396  runs/v07/data/complete.json' | sha256sum -c -
python -m worldevidence.visual_dynamics --stage train --data runs/v07/data --upstream runs/v07/le-wm --out runs/v07/fresh --max-new-epochs 48
python -m worldevidence.visual_dynamics --stage evaluate --data runs/v07/data --upstream runs/v07/le-wm --out runs/v07/fresh
)
```

To reproduce the published forecasts using the six original model checkpoints, prepare the V7 data and upstream source as above, then run the frozen evaluation instead of retraining:

```bash
(
set -e
source .venv-v07/bin/activate
python scripts/verification/v07.py stage \
  --archive runs/archives/worldevidence-visual-v7.zip \
  --reference runs/reproduction/runs/v07/reference \
  --fresh runs/reproduction/runs/v07/frozen
(
cd runs/reproduction
python -m worldevidence.visual_dynamics --stage evaluate --data runs/v07/data --upstream runs/v07/le-wm --out runs/v07/frozen
)
python scripts/verification/v07.py compare \
  --reference runs/reproduction/runs/v07/reference \
  --fresh runs/reproduction/runs/v07/frozen \
  --out runs/v07/verification
)
```

On the recorded T4 environment, the six frozen models reproduced all 122,880 forecasts and 12,000 aggregate statistics exactly. Fresh retraining with the same data and seeds produced different numerical values. V6 fresh closed-loop execution reproduced all 2,560 success labels and 5,120 support labels; eight contact-sensitive trajectories differed, and their recorded-command replays matched the original physical states. For FetchSlide under noisy joint dynamics, fresh history-minus-reactive mean utility was 0.13043 (95% interval −0.02551 to 0.28812), compared with the original 0.15495 (0.00663 to 0.30253).

For V8, use Python 3.12.12 and the [V8 CUDA environment](config/env/v08.txt). Run `python eval.py plan V8` for the original feature extraction, 18-model fit, 24-model evaluation, and numerical comparison commands. On T4, all 11,796,480 feature values, fitted model tensors and 4,147,200 evaluation values reproduced exactly.

</details>

<details>
<summary>V13–V15: Sequential goals, candidate history and ALOHA</summary>

For V13 and V14, use the root dependencies (NumPy 1.26.4, Gymnasium 1.2.0, Gymnasium Robotics 1.4.0 and MuJoCo 3.2.7). The following commands run all recorded contexts and candidate menus.

```bash
(
cd runs/reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
python -m worldevidence.sequential_v13 --stage collect --root runs/v13 --limit 320
python -m worldevidence.sequential_v13 --stage fit --root runs/v13
python -m worldevidence.sequential_v13 --stage evaluate --root runs/v13 --limit 480
python -m worldevidence.sequential_v13 --stage audit --root runs/v13
python -m worldevidence.paired_v13 --root runs/v13 --out runs/v13/paired-outcomes.json
python -m worldevidence.matched_history_v14 --root runs/v13 --out runs/v14 --stage collect --limit 96
python -m worldevidence.matched_history_v14 --root runs/v13 --out runs/v14 --stage audit
)
```

V15 uses the pinned Mobile ALOHA release and DINOv2 encoder. Run on Linux x86-64 with a CUDA-capable GPU and Python 3.11. The pinned `imageio-ffmpeg` wheel supplies the recorded FFmpeg/libdav1d binary for this platform.

```bash
(
set -e
python3.11 -m venv .venv-v15
source .venv-v15/bin/activate
pip install -r config/env/v15.txt
cd runs/reproduction
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
python -c "import hashlib; from pathlib import Path; from worldevidence.aloha_v15 import decoder; p=Path(decoder()); assert hashlib.sha256(p.read_bytes()).hexdigest()=='e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99'; print(p)"
python -m worldevidence.aloha_v15 --root runs/v15 --stage prepare
python -m worldevidence.aloha_v15 --root runs/v15 --stage evaluate
python -m worldevidence.aloha_v15 --root runs/v15 --stage audit
)
```

</details>

<details>
<summary>PLA04E: Numerical verification and native replays</summary>

<a id="pla04e-numerical-verification-and-native-replays"></a>

Use Python 3.12 and the PLA04E requirements. Verify and extract the released measurement bundle into a separate workspace.

```bash
(
set -e
python eval.py archives runs/archives --id PLA04E
python3.12 -m venv .venv-pla04e
source .venv-pla04e/bin/activate
pip install -r experiments/pla/pla04e/requirements.txt
python -m zipfile -e runs/archives/WorldEvidence_PLA04E_CPU_Complete.zip runs/pla04e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/verification/pla04e.py --root runs/pla04e/WorldEvidence_PLA04E
(
cd runs/pla04e/WorldEvidence_PLA04E
python direct_replay.py
cd asymmetry
python verify_asym.py
)
)
```

The portable verification retains the original state and decision checks and applies a 1e-13 numerical tolerance to the paired-slope predictions, consistent with the tree-predictor comparison. The archived verifier and measurements are unchanged.

</details>

<details>
<summary>PLA05A: Sequential physical evidence</summary>

<a id="pla05a-sequential-physical-evidence"></a>

Use Python 3.12 and a C compiler:

```bash
(
python3.12 -m venv .venv-pla05a
source .venv-pla05a/bin/activate
cd runs/reproduction/experiments/pla05a/independent_replication
python -m pip install -r requirements.txt
python check_native.py
python replicate.py --out run --workers 8
python verify.py --out run --workers 4
python depth_study/run_depth.py
python depth_study/posterior_cue.py
python depth_study/verify_depth.py
python depth_study/shield_cue.py
python depth_study/verify_shield.py
python depth_study/ablation_extra/run_extra.py
python depth_study/ablation_extra/verify_extra.py
python scaling_study/experiment.py
python scaling_study/import_shared.py
python scaling_study/verify.py
python memory_study/memory_study.py
python memory_study/verify.py
python memory_study/calibration_gate.py
python memory_study/verify_gate.py
python physical_id/corrective.py --split development2
python physical_id/corrective.py --split test
python deadline_study/run_deadline.py --out deadline_study/run
)
```

</details>

<details>
<summary>PLA05B/C and supporting studies</summary>

<a id="pla05bc-and-supporting-studies"></a>

With Python 3.12 and the [CPU environment](config/env/pla05bc.txt), set the paths to the corresponding experiment archives.

```bash
(
python3.12 -m venv .venv-pla05bc
source .venv-pla05bc/bin/activate
pip install -r config/env/pla05bc.txt
python eval.py pla05b --archive "$PLA05B_ARCHIVE" --output runs/pla05b
python eval.py pla05c --archive "$PLA05C_ARCHIVE" --output runs/pla05c
)
```

[DecisionEvidence](experiments/supporting/decision_evidence/) and [Confirmatory evaluation](experiments/supporting/confirmatory/) provide their own source and protocol files. For DecisionEvidence, use MuJoCo 3.3.7 with Python 3.12, NumPy, SciPy and Matplotlib; run `python decision_evidence.py` and `python verify.py` in the extracted experiment directory. The confirmatory study uses its supplied environment and protocols.

</details>

<details>
<summary>PLA03A–E: PushObj CPU evaluations</summary>

<a id="pushobj-cpu-evaluations"></a>

Use Python 3.12.16 on Linux and the pinned [PushObj environment](config/env/pushobj-cpu.txt). Set `ASSETS`, `ADA` and `OPT` to absolute paths. Use a separate working copy of each extracted study archive.

```bash
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.3.5 scipy==1.17.0 gym==0.23.1 pymunk==6.8.0 pygame==2.6.1 einops==0.4.1 hydra-core==1.3.2 opencv-python-headless==5.1.0.95 scikit-image==0.26.0 shapely==2.2.0 imageio==2.38.2 matplotlib==3.10.8 pillow==13.0.0 pandas==2.2.3 psutil==7.2.2 pyyaml==6.0.3 tqdm==4.70.2 wandb==0.31.3 scikit-learn==1.8.0 joblib==1.5.3 mujoco==3.3.7
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
```
```bash
python scripts/data/pushobj.py --output "$ASSETS"
git clone https://github.com/agentic-learning-ai-lab/adajepa.git "$ADA"
git -C "$ADA" checkout --detach 51d8665b7978824bd218decab9e05ddb6eb1f47b
git clone https://github.com/akshaymete/optta.git "$OPT"
git -C "$OPT" checkout --detach 6b0ba9239359133f8c567d6f040ea4faceac961b
export CK="$ASSETS/checkpoints/pushobj_shape_shift/checkpoints/model_latest.pth"
export CFG="$ASSETS/checkpoints/pushobj_shape_shift/hydra.yaml"
```
Restore the publisher training configuration in each study directory:

```bash
sha256sum -c SHA256SUMS
python - <<'PY'
import json, hashlib, os, pathlib, shutil
root = pathlib.Path.cwd()
cfg = pathlib.Path(os.environ["CFG"])
manifest = json.loads((root / "source_assets.json").read_text())
with cfg.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == manifest["training_config"]["sha256"]
for member in manifest["training_config"]["restore_relative_paths"]:
    shutil.copyfile(cfg, root / member)
PY
```

<a id="pla03a"></a>

**PLA03A**

Run the three splits in the extracted PLA03A directory. Keep the recorded audit and episode files for numerical reaggregation.

```bash
for split in smoke dev test; do
 python native_pilot.py --source "$ADA" --checkpoint "$CK" --train-config recovered_training_config.yaml --device cpu --threads 4 --split "$split" --out results
done
python physical_readout.py --source "$ADA" --checkpoint "$CK" --train-config recovered_training_config.yaml --device cpu --threads 4 --root results
python analyze.py --root results
python -m unittest -v test_pla03.py
```

<a id="pla03b"></a>

**PLA03B**

Use separate working copies for the initial and final development protocols. In the initial copy, use protocol_dev_initial.json as protocol.json. In the final copy, preserve the final protocol and rename its existing results directory before running.

```bash
python native_mpc.py --source "$ADA" --checkpoint "$CK" --backend ada --arms frozen adajepa --split dev --device cpu --threads 4 --out initial_output
python native_mpc.py --source "$OPT" --checkpoint "$CK" --backend optta --split dev --device cpu --threads 4 --out initial_output
```
```bash
for split in dev test; do
 python native_mpc.py --source "$ADA" --checkpoint "$CK" --backend ada --split "$split" --device cpu --threads 4
 python native_mpc.py --source "$OPT" --checkpoint "$CK" --backend optta --split "$split" --device cpu --threads 4
done
python memory_diagnostic.py --source "$ADA"
python memory_identifiability.py
python oracle_menu.py --source "$ADA"
python oracle_rescue.py --source "$ADA"
python paired_goal_data.py --source "$ADA"
python analyze.py
python verify.py
```

<a id="pla03c"></a>

**PLA03C**

Use a fresh output directory (NEW_RESULTS). The paired-goal inputs remain pinned; paired_goal_data.py can regenerate these in a separate directory.

```bash
for budget in base high; do
 if [ "$budget" = base ]; then
  python followup.py --source "$ADA" --checkpoint "$CK" --backend ada --arms frozen --budget "$budget" --device cpu --out "$NEW_RESULTS" --threads 2 --menu
 else
  python followup.py --source "$ADA" --checkpoint "$CK" --backend ada --arms frozen --budget "$budget" --device cpu --out "$NEW_RESULTS" --threads 2
 fi
 python followup.py --source "$ADA" --checkpoint "$CK" --backend ada --arms adajepa --budget "$budget" --device cpu --out "$NEW_RESULTS" --threads 2
 python followup.py --source "$OPT" --checkpoint "$CK" --backend optta --arms optta --budget "$budget" --device cpu --out "$NEW_RESULTS" --threads 2
done
python analyze_followup.py --root "$NEW_RESULTS"
python endpoint_diagnostic.py --source "$ADA" --checkpoint "$CK" --device cpu --out "$NEW_RESULTS/endpoint_diagnostic"
python analyze_endpoint.py --root "$NEW_RESULTS/endpoint_diagnostic"
```

<a id="pla03d"></a>

**PLA03D**

Use a fresh run directory with the source protocols and configuration. B_ROOT and C_ROOT refer to the extracted PLA03B/C reference inputs. The friction extension generates development trajectories and evaluates calibration/test.

```bash
for split in development calibration test; do
 python generate.py --source "$ADA" --split "$split"
done
for split in development calibration test; do
 python native.py --source "$ADA" --checkpoint "$CK" --split "$split" --device cpu --threads 2
done
python analyze.py
(
 cd friction_extension
 for split in development calibration test; do
  python generate.py --source "$ADA" --split "$split"
 done
 for split in calibration test; do
  python native.py --source "$ADA" --checkpoint "$CK" --split "$split" --device cpu --threads 2
 done
 python analyze.py
)
python prior_factor_audit.py --prior-b "$B_ROOT" --prior-c "$C_ROOT" --source "$ADA" --out results/prior_factor_audit.json
python verify.py --root .
```

<a id="pla03e"></a>

**PLA03E**

Use a fresh run directory with source configuration and protocols. Regenerate the split outputs and run the native MuJoCo verification.

```bash
for split in development calibration test; do
 python generate.py --source "$ADA" --split "$split"
 python native.py --source "$ADA" --checkpoint "$CK" --split "$split" --device cpu --threads 2
done
(
 cd calibration_extension
 python generate.py --source "$ADA" --split calibration
 python native.py --source "$ADA" --checkpoint "$CK" --split calibration --device cpu --threads 2
)
python analyze.py
python probe_sensitivity.py
(
 cd mujoco_physics
 python run.py --split development
 python run.py --split test
 python qualify.py
)
python verify.py
```

</details>

<details>
<summary>PLA04A and supporting studies: PushObj planning inputs</summary>

<a id="pushobj-planning-inputs"></a>

The three studies use the same 74 segments from AdaJEPA's pinned PushObj evaluation data. Set ASSETS and STUDY to absolute paths.


**Download**

```bash
python scripts/data/pushobj.py --output "$ASSETS"
```

**PLA04A**

```bash
python scripts/data/pushobj_targets.py --assets "$ASSETS" \
  --output "$STUDY/native_planning_continuation/targets.json" \
  --training-config "$STUDY/native_planning_continuation/recovered_training_config.yaml"
```

**DecisionEvidence**

```bash
python scripts/data/pushobj_targets.py --assets "$ASSETS" \
  --output "$STUDY/native_continuation/planning/targets.json" \
  --training-config "$STUDY/native_continuation/planning/recovered_training_config.yaml" \
  --training-config "$STUDY/native_continuation/correspondence/recovered_training_config.yaml"
```

**Confirmatory planning**

```bash
python scripts/data/pushobj_targets.py --assets "$ASSETS" \
  --output "$STUDY/planning/targets.json" \
  --training-config "$STUDY/planning/recovered_training_config.yaml" \
  --training-config "$STUDY/correspondence/recovered_training_config.yaml"
```

**Confirmatory recorded-data evaluation**

```bash
python fetch_public_data.py
python robot_records/run.py --extract
python bridge_audit/audit.py
python robot_records/ood_sensitivity.py
```

</details>

<details>
<summary>PLA05L: ContextWorld paired response and appearance</summary>

<a id="pla05l-contextworld-paired-response"></a>

Use ContextWorld code revision `7eb848164657b0e643c4e6f452eda2e04f08ed39` and dataset revision `7333a70f44bbe96ed84ac8dfb565e65766cd2194`. Extract the PLA05IJK input archive under `previous/` from the PLA05L working directory. Training, development and test splits remain separate; these are predictive diagnostics on simulation records.

```bash
mkdir -p previous
unzip -q /path/to/WorldEvidence_PLA05IJK_Reproduction.zip -d previous
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd previous/WorldEvidence_PLA05IJK
python pla05i/fetch.py --tasks robot_arm_mass,cube_gripper_carry --split training
python pla05i/fetch.py --tasks robot_arm_mass,cube_gripper_carry --split development
cd ../..
for task in robot_arm_mass cube_gripper_carry; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --task "$task" --stage fit
done
cd previous/WorldEvidence_PLA05IJK
python pla05i/fetch.py --tasks robot_arm_mass,cube_gripper_carry --split test
cd ../..
for task in robot_arm_mass cube_gripper_carry; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py --task "$task" --stage test
done
```
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python brightness.py fit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python brightness.py eval
python verify.py
python ratio_ci.py
python verify_brightness.py
```
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python harder_appearance.py
python verify_harder.py
```

</details>

<details>
<summary>PLA05N: LeWM Reacher checkpoint scoring</summary>

<a id="pla05n-lewm-reacher"></a>

Place the PLA05N directory alongside PLA05L, with the ContextWorld inputs prepared above. Evaluate matched, swapped and repeated-query histories using frozen weights. Fit the scalar response gain on 64 development pairs; evaluate the 64-pair test prefix and full 256-pair set separately. The first test prefix was inspected before the full analysis.

```bash
git clone https://github.com/galilai-group/stable-worldmodel.git stablewm
git -C stablewm checkout addbab40377da680dadbfbc90250fe749f6f57e3
curl -fL https://huggingface.co/quentinll/lewm-reacher/resolve/62adae4b71dc474ddf8f794c476ebfe737a743ca/config.json -o config.json
curl -fL https://huggingface.co/quentinll/lewm-reacher/resolve/62adae4b71dc474ddf8f794c476ebfe737a743ca/weights.pt -o weights.pt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6 einops==0.8.2 pylance==15.0.0 numpy pillow pyyaml
python run_native.py --count 64 --threads 4 --batchpairs 4
cp test_results.json test64_results.json; cp test_predictions.npz test64_predictions.npz
python run_native.py --count 256 --resume --threads 4 --batchpairs 4
python run_native.py --split development --count 64 --threads 3 --batchpairs 4
python gain_repair.py fit
python gain_repair.py evaluate
```

</details>

<details>
<summary>PLA05Q: Native Cube, Reacher and source-suite checks</summary>

<a id="pla05q-cube"></a>

**Cube control.** Use the three pinned PreplayWM Cube suites, OGBench UR5e/Robotiq physics and the source wrapper. The invisible wall is an analytic state intervention; mass changes modify body mass/inertia. The state-feedback controller uses privileged pose, and the first-hit criterion is 40 mm within 200 controls. Run from the extracted `pla05q_cube/` directory.

```bash
git clone https://github.com/Zihan-Zoe/PreplayWM.git source
git -C source checkout 9ed4ab2ad5a4ee11cbf6ea4ae3beda4a3e47ca48
git clone https://github.com/seohongpark/ogbench.git ogbench_source
git -C ogbench_source checkout 6eda27402c69681cfe584cc9f3a3fe2a24ec9163
python -m pip install --target deps -r requirements.txt
export PYTHONPATH=deps:ogbench_source MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c frozen.sha256
sha256sum -c mass_frozen.sha256
sha256sum -c ablation_frozen.sha256
sha256sum -c durability_frozen.sha256
python run.py --start 0 --stop 50
python mass.py --start 0 --stop 50
python ablation.py --start 0 --stop 50
python durability.py
python verify.py
python verify_durability.py
python replay_frames.py
```

<a id="pla05q-source-suite-checks"></a>

**Source-suite checks.** From the extracted archive root:

```bash
git clone https://github.com/Zihan-Zoe/PreplayWM.git pla05q_audit/upstream
git -C pla05q_audit/upstream checkout 9ed4ab2ad5a4ee11cbf6ea4ae3beda4a3e47ca48
git clone https://github.com/galilai-group/stable-worldmodel.git preplay_reacher/stablewm
git -C preplay_reacher/stablewm checkout 21446f1ede6d5284e981bd7b47f432b994e6d812
python -m venv .venv
. .venv/bin/activate
pip install numpy==2.3.5 matplotlib==3.10.8 Pillow pygame==2.6.1 pymunk==7.4.0 opencv-python-headless==5.1.0.95 shapely==2.2.0 gymnasium==1.4.0
python pla05q_audit/audit_suites.py
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYTHONPATH=preplay_reacher/stablewm python pla05q_audit/probe_pusht.py
```

<a id="pla05q-reacher"></a>

**Reacher control.** In `preplay_reacher/`, use Python 3.12, the pinned StableWM and PreplayWM sources and the published Reacher suite records. The state-feedback comparison uses observed proprioception, not the hidden obstacle geometry or a visual learned planner.

```bash
MUJOCO_GL=egl python audit_wrapper.py
MUJOCO_GL=egl python run_state_detour.py
MUJOCO_GL=egl python render_state_detour.py
python verify_reacher_records.py
```

<a id="pla05q-checkpoint-evaluation"></a>

**Checkpoint comparison.** Use the pinned checkpoint sources and the separate learned Reacher damping evaluation. The source-suite wrapper is unchanged; state-feedback and checkpoint evaluation are distinct procedures. Inspect the [study configuration](config/eval/studies.json) for the corresponding source and output paths.

</details>

## Evaluation

Native simulator experiments (PLA05H rollouts, PLA05I observer, PLA05J/K planning, and PLA05M/O/P sequential goals):

```bash
(
python3.12 -m venv .venv-native
source .venv-native/bin/activate
pip install -r experiments/pla/pla05j-k/requirements_native.txt
python eval.py native all --output runs/native
)
```

Replace `all` with a study ID to run it separately. Each run writes to a new directory and compares its summary with the saved results.

[Results](results/catalog.csv) · [V1–V15](results/development/) · [PLA](results/pla/) · [Benchmark comparisons](results/evaluations/) · [Evaluation code](experiments/evaluations/)

```bash
python eval.py results V12
python eval.py results PLA05R --output runs/results/pla05r
python eval.py reaggregate V13 --output runs/results/v13
python eval.py verify-results
python eval.py list PUSHT_TABLE
python scripts/data/study_archives.py --id PUSHT_TABLE --output runs/downloads
python eval.py collect-archives runs/downloads --id PUSHT_TABLE --output runs/archives
python eval.py checkpoint-table runs/archives --output runs/pusht_checkpoint_table.json
```

Reaggregation recalculates the recorded V12–V15 summaries. The checkpoint-table command recomputes the six-model PushT comparison from the source episode archives. It requires the five checksum-pinned inputs listed by `PUSHT_TABLE`; the complete check covers 600 episodes and 500 matched start/goal comparisons. The [PushT runners and protocols](experiments/pla/pla05r/pusht/) are grouped together; the publisher checkpoint files and runtime sources are pinned in the manifest and study configuration. Native execution follows the per-study protocols. Recorded-command replay and new policy inference are separate checks: in PLA05D, the 112 base and extension success outcomes and all 48 adaptive final outcomes matched; two of 48 adaptive ever-success outcomes differed during fresh inference. In PLA05F, fresh policy inference matched 196/200 final-success outcomes and all 200 query budgets. The original recorded results remain the reference for numerical comparison.

<details>
<summary>PLA05R: GOLeWM Cube checkpoint evaluation</summary>

<a id="pla05r-golewm-cube-checkpoint-evaluation"></a>

Use the published GOLeWM Cube checkpoint and three ContextWorld fragments. The reader downloads the exact weights, configurations, selected fragments, action normalization and publisher scoring function.

```bash
(
set -e
python3.12 -m venv .venv-golewm-cube
source .venv-golewm-cube/bin/activate
pip install -r config/env/golewm-cube.txt
python scripts/data/golewm_cube.py --output runs/reproduction/experiments/pla05r/golewm
cd runs/reproduction/experiments/pla05r/golewm
git clone https://github.com/JunkyByte/GOLeWM.git source
git -C source checkout aaa800c56e53d216a8d6071f1e4207060412b89c
echo 'd0add2b508b9c11f41d1082aa18613323af4f16c1849c717424c8bf3223c707b  run.py' | sha256sum -c -
echo '3aad473200724702a580aeb4aaf0bf220133037ede1a20b0601445abdfb93bf5  PROTOCOL.md' | sha256sum -c -
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python run.py --stage fit
python run.py --stage test
python verify.py
python verify_publisher.py
)
```

The residual head is fitted on 32 training pairs, selected on 32 development pairs and evaluated on 32 disjoint held-out pairs across all 14 conditions. Results are available under [PLA05R](results/pla/pla05r/).

</details>

## License

WorldEvidence’s original code is licensed under [MIT](LICENSE), and author-generated research artifacts under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party implementations retain their original license notices; publisher datasets and checkpoints are governed by their respective [terms](data/manifest.json).

## Citation

```bibtex
@misc{basak2026worldevidence,
  title={WorldEvidence: From Physical Experience to Decisions with World Models},
  author={Basak, Riya},
  year={2026},
  howpublished={Research Square},
  doi={10.21203/rs.3.rs-12242340/v1},
  url={https://www.researchsquare.com/article/rs-12242340/v1},
  note={Preprint, version 1}
}
```
