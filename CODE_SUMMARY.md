# Submit Code Summary

This folder contains Python source files selected from:

- `baselines_iid`
- `training_iid_V2`

Only `.py` files are included. Data files, logs, generated results, caches, and shell scripts are intentionally excluded.

## baselines_iid

This directory contains IID baseline inference and evaluation code for survey-answer prediction.

- `baseline_zeroshot.py`: zero-shot prompting baseline without persona or examples.
- `baseline_persona.py`: persona/life-history conditioned baseline.
- `baseline_persona_random_lifehistory.py`: control baseline using length-matched random life-history text.
- `baseline_fewshot_nopersona.py`: few-shot baseline using previous answers but no persona.
- `baseline_persona_fewshot.py`: few-shot baseline combining persona/life history and answer examples.
- `baseline_split_persona.py`: experiments using different subsets of split persona/life-history components.
- `profile_template.py`: shared prompt template utilities for persona-based prompting.
- `a.py`: LLM provider/client/model-name helper utilities.
- `outputs/*/*.py`: analysis/plotting helpers kept as Python source only.
- `split_persona/data/sample_questions.py`: utility for sampling question subsets.

## training_iid_V2

This directory contains IID model-training, evaluation, and ablation code.

- `sft.py`: standard persona-conditioned supervised fine-tuning pipeline.
- `dpo.py`: persona-conditioned DPO training pipeline.
- `sftpro.py`: SFT-Pro training with prompt-question examples.
- `sftpro_batched_eval.py`: SFT-Pro variant with batched evaluation.
- `sft_pro_max_V0.py`: earlier SFT-Pro-Max training/evaluation implementation.
- `sft_pro_max_V1.py`: main SFT-Pro-Max implementation with curriculum prompt-shot scheduling and batched option scoring.
- `EXP3/*.py`: plotting scripts for EXP3 summaries and shot-sweep figures.
- `small_EXP/*.py`: small-scale sweep analysis and controlled SFT-Pro evaluation code.
- `small_EXP_CL_k/*.py`: curriculum-learning schedule ablation code.
- `small_EXP_Hyperparameter/*.py`: hyperparameter sweep training variant.
- `small_EXP_domain_acc/*.py`: domain-level accuracy analysis/training variant.
- `small_EXP_domain_num/*.py`: train-domain-count ablation, including matching persona few-shot baseline and local config helpers.
- `small_EXP_person_num/*.py`: train-person-count ablation and local baseline/config helpers.
- `small_EXP_persona/*.py`: persona-part ablation, persona splitting, and local config helpers.
- `small_EXP_causal/*.py`: causal/input-mode ablation for persona and few-shot context.
- `small_EXP_probing/*.py`: hidden-state extraction and probing classifiers.
- `small_EXP_time_cost/*.py`: API token/cost estimation utilities and model price/name mapping.
- `*/data/sample_questions.py`: reusable Python utility for sampling question subsets; no underlying data files are included.

## Submission Contents

- Python files copied: 58
- Excluded: JSON, TXT, XLSX, NPZ, PDF, TSV, logs, `__pycache__`, `.sh`, `.bash`, and other generated artifacts.
- Directory structure is preserved so imports and relative paths remain understandable.
- Privacy cleanup: hardcoded API keys, service URLs, machine-local paths, internal data source filenames, and prompt-dumping debug prints were removed from the submission copy.
