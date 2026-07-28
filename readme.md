# KCMP Reproduction

This repository contains our reproduction of **KCMP** (Knowledge-Calibrated Memory Probing),
based on the official implementation, released for review purposes.

## Purpose

This code is provided to allow reviewers to verify the fairness and fidelity of our
KCMP reproduction used as a baseline in our paper.

## Configuration used in our reproduction

Due to compute and API-cost constraints, our reproduction corresponds to the
**simplified configuration** of KCMP:

- **No quality filtering** (`noFilter` mode)
- **No CLIP-based question selection**
- Confuser options are generated using an open-source / API model (configured via
  environment variables) rather than GPT-4o

We use the original KCMP scoring logic (`eval_auc.py`) without modification.

## Pipeline

1. `ObjColor_image_analysis.py` — object/color analysis (SAM + API model)
2. `ObjColor_confuser_gen_noFilter.py` — confuser option generation (noFilter)
3. `ObjColor_traverse.py` — target-model inference (`--filter_apply noFilter`)
4. `eval_auc.py` — membership scoring / AUC evaluation

## Setup

```bash
conda create -n kcmp python=3.10 -y
conda activate kcmp
pip install -r requirements.txt
```

Configure API access via environment variables:

```bash
export OPENAI_API_KEY=<your_key>
export OPENAI_BASE_URL=<your_base_url>
```

Update model paths in `infer_utili/load_model_utili.py` to point to your local models.

## Note

`ObjColor_confuser_gen_Filter.py` and `get_clipScore.py` correspond to the full-configuration
components (quality filtering and CLIP-based selection), which were **not used** in this
reproduction. They are included for completeness.

## Data

We use the public [VL-MIA-image](https://huggingface.co/datasets/JaineLi/VL-MIA-image) dataset.
