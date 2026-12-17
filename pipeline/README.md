# Revision pipeline (items: checkpoint audit, bootstrap CIs, error-by-distance, extra seeds)

Everything is a function of saved per-sample predictions, so CIs and error tables come for free once the runs finish.

## 0. Setup (your GPU machine)
    pip install torch torchvision scikit-learn scipy pandas pillow      # + timm only if you want real ConvNeXt V2
    python selftest.py                       # must print ALL SELF-TESTS PASSED

## 1. Checkpoint-rule audit (15 min)  -> decides whether old numbers can be kept
    python audit_selection.py path\to\your_proposed_model_train_script.py
Read the printed lines. The checkpoint must be chosen from the VALIDATION loader. The five baseline scripts you sent
(train.py, train_v2_fixed ... train_v5) are fine: they evaluate the test set once, after the training loop.
The new train.py enforces this by construction and stores `selection_split: validation` in every run.json
(analyze.py refuses runs where it is not).

## 2. Time one epoch first, then run
    python train.py --data "D:\spine\lab data\Foramina_Detection" --config both --epochs 1 --out runs\_timing

The four ablation rows (1 seed) + 4 extra seeds of CE and the full method = 12 runs:
    python run_grid.py --data "D:\spine\lab data\Foramina_Detection" --configs ce,ord,fat,both --seeds 0 -- --epochs 50 --lam2 <YOUR VALUE>
    python run_grid.py --data "D:\spine\lab data\Foramina_Detection" --configs ce,both --seeds 1,2,3,4 -- --epochs 50 --lam2 <YOUR VALUE>
Runs are resumable (finished runs are skipped). For 5-fold CV instead: add `--protocol cv5` (each seed = 5 runs per config).
Controls (plan item 8):  --config fat --mask_mode shuffled   and   --mask_pct 60 / 80.   Real ConvNeXt V2: --backbone convnextv2_t

## 3. Analyze
    python analyze.py --runs runs --out results --ref ce
-> results\summary.md: main metrics (mean ± SD over seeds, 95% patient-bootstrap CI), paired differences vs CE,
   errors by grade distance (1/2/3-grade, Normal<->Severe, >=2-grade rate with CI), per_seed_metrics.csv.

## Decisions you must confirm (defaults chosen)
* --lam2 default 0.5 is a PLACEHOLDER. Use the value from your original experiments.
* macro-SWMM = mean over true grades of 1 - mean|error| / dmax_c, dmax_c = max(c, 3-c) = (3,2,2,3). Inferred from the
  plan's "always-Normal = 0.375"; selftest.py reproduces 0.820 (pooled) and 0.375 (macro) on the paper's test counts.
* The split is NEW (patient-level, grade-stratified, seed 42): the old 282-sample test set cannot be reconstructed because
  split.py is missing. Every table must be regenerated from these runs; old numbers (0.638/0.671) are not comparable.
* Both a class-weighted loss and a weighted sampler are on, as in the paper (use --sampler none to drop the sampler).
* Train and test crops are both resized straight to 224 (the old scripts used an extra 64x64 step for training only).
* ConvNeXt-T default = torchvision V1 (what your old code used). The timm V2 path is untested here (no timm).
* No pretrained weights could be downloaded in the build sandbox; smoke tests used random init. Pretrained=ImageNet by default.
