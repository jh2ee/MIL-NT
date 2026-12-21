# MIL-NT for APOE-Based Alzheimer’s Disease Classification

Participant-level Alzheimer’s disease (AD) vs. cognitively normal (NC) classification using paired APOE SNP windows.

## Model

- Encode both sequences at each APOE locus with the same frozen Nucleotide Transformer 2.5B multi-species backbone. [Model card](https://huggingface.co/InstaDeepAI/nucleotide-transformer-2.5b-multi-species)
- Subtract the first CLS embedding from the second at each locus, then combine the differences with two-head gated attention to predict one label per participant. [Attention-based MIL](https://proceedings.mlr.press/v80/ilse18a.html)

## Data

- **Cohort.** The local ADNI cohort contains 623 participants, with 436 for training, 62 for validation, and 125 for testing.
- **Input.** Six paired SNP-centered windows per participant. Keep the loci in the same order in both sequence columns and separate adjacent windows with `[SEP]`.
- **CSV format.** One row per participant with `Individual_ID`, `Sequence_1`, `Sequence_2`, and `Phenotype`. Use the same binary `0`/`1` label mapping in all three splits.
- **Local files.** Place the ADNI-derived `train.csv`, `val.csv`, and `test.csv` under `data/`.

## APOE-only classification accuracy

The DeepSEA, KEGRU, and DeeperBind scores are 5-fold means from a published ADNI benchmark. SNP2Vec’s score is a 10-fold mean from its Hong Kong cohort. The model references point to the original papers.

| Model | Accuracy | Model reference |
| --- | ---: | --- |
| **MIL-NT** | **66.13%** | — |
| DeepSEA | 65.86% | [Zhou & Troyanskaya, 2015](https://www.nature.com/articles/nmeth.3547) |
| KEGRU | 64.71% | [Shen et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6189047/) |
| DeeperBind | 62.60% | [Hassanzadeh & Wang, 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC7302108/) |
| SNP2Vec (Dipformer) | 61.10% | [Cahyawijaya et al., 2022](https://aclanthology.org/2022.bionlp-1.14.pdf#page=9) |

SNP2Vec reports 64.30% with APOE plus 20 kb of surrounding sequence. [SNP2Vec, Table 3](https://aclanthology.org/2022.bionlp-1.14.pdf#page=9)

## Run the code

- The `src/` directory contains the training entry point, model, data loader, encoder wrappers, and utilities.
- Run the commands from the repository root so `data/` and `output/` resolve relative to it.
- Install a CUDA-enabled PyTorch build for FP16 training, then install the Python dependencies below.

```bash
python -m pip install transformers numpy pandas scikit-learn tensorboard tqdm
```

### Train

```bash
MODEL_ARGS=(
  --pair_bag_mil --pair_bag_sep --sep_token '[SEP]'
  --id_col Individual_ID --label_col Phenotype
  --sequence_col1 Sequence_1 --sequence_col2 Sequence_2
  --task classification --num_classes 1
  --foundation_backbone nt
  --pretrained_name InstaDeepAI/nucleotide-transformer-2.5b-multi-species
  --foundation_pool cls --freeze_foundation
  --mil_heads 2 --mil_hidden 256 --mil_dropout 0.1
  --batch_size 1 --eval_batch_size 1 --val_max_loci_per_bag 0
)

python src/trainer.py --mode train "${MODEL_ARGS[@]}" \
  --train_csv data/train.csv --val_csv data/val.csv \
  --epochs 100 --lr 0.0001 --warmup_steps 200 --seed 42 --fp16 \
  --save_dir output/mil-nt
```

### Test

- Reuse `MODEL_ARGS` from the training block in the same Bash session.
- Load `best_acc.pt`, which the trainer selects by validation accuracy. Allow about 9.5 GiB per saved checkpoint because each contains the backbone weights.

```bash
python src/trainer.py --mode test "${MODEL_ARGS[@]}" \
  --test_csv data/test.csv \
  --ckpt_path output/mil-nt/runs/best_acc.pt
```
