# SAFA · Semantic-Aligned Factor Annotation

This repository contains the camera-ready implementation of SAFA and the statistical proxy annotator. Both annotators produce six scores per user–item interaction: relevance, difference, diversity, novelty, quality, and unpopularity. The commands below cover Serendipity-2018, SerenLens Books, and SerenLens Movies.

## 1. Install the environment

Run the commands from the repository root in Bash on Linux or WSL2. The training settings target one NVIDIA GPU with BF16 support and 24 GB VRAM, as in the paper's RTX 4090 setup.

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
~~~

Use the same Hugging Face model directory for training and annotation. The original experiments used a local directory named `Llama-3-8b` with the Llama 3.1 8B Instruct configuration. Use that local checkpoint if available, or obtain the corresponding weights from Meta. In WSL, Windows drives appear under `/mnt`, for example `/mnt/e/code/models/Llama-3-8b`. [Meta Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

## 2. Prepare the source datasets

- Download `serendipity-sac2018.zip` and extract `answers.csv`, `training.csv`, and `movies.csv`. [GroupLens Serendipity-2018](https://lenskit.grouplens.org/datasets/serendipity-2018/)
- Obtain both full SerenLens CSVs with Git LFS. The downloaded files contain the CSV records and are approximately 498 MB and 155 MB, respectively. [SerenLens repository](https://github.com/zhefu2/SerenLens)

~~~text
data/
  serendipity-sac2018/
    answers.csv
    training.csv
    movies.csv
  SerenLens/
    SerenLens_Books.csv
    SerenLens_Movies.csv
~~~

The following SHA-256 digests identify the source files used for the camera-ready experiments. Use `sha256sum` in Bash or `Get-FileHash -Algorithm SHA256` in PowerShell to compare downloads.

| File | SHA-256 |
| --- | --- |
| `answers.csv` | `b28fa4dbc472253d55b3a81b94de21f18ab2dc30ab4840bacc880350284fe95` |
| `training.csv` | `2afa5ade23e2eeaf0b0aee8e80d2e15dbd8193fa4610fc66fb3cb8d37f8f18b8` |
| `movies.csv` | `6fc524f77aaa12d8ac37fa2db548c0bcb748b18fc17233ef410e7c7e4ada1bea` |
| `SerenLens_Books.csv` | `5dc3eb6cf1cd07a796c8b10f986810573357209846adb80a84e335c314113885` |
| `SerenLens_Movies.csv` | `74460e2f516c12ec3366bb50bdd0e74698e5e0e898c75bfaebf0823489035bd3` |

~~~bash
python scripts/prepare_serendipity2018_seren_label.py
~~~

This step writes `answers_with_seren_label.csv`. It averages the available responses to `s4`, `s5`, and `s6` for each interaction. The dataset builder drops missing labels and applies `seren_label >= 3.0` for Serendipity-2018. SerenLens retains its source binary labels.

## 3. Generate proxy annotations

~~~bash
export CUDA_VISIBLE_DEVICES=0
LIGHTGCN_EPOCHS=80 LIGHTGCN_BATCH_SIZE=8192 LIGHTGCN_EARLY_STOP_PATIENCE=0 \
  bash scripts/run_proxy_factor_pipeline.sh
~~~

The pipeline trains LightGCN with seed 42, then computes and calibrates the proxy scores. It writes the following files to `outputs/proxy_factors/`. Each contains six `proxy_*` score columns. The Serendipity-2018 training-interaction file also provides the calibration reference.

- `serendipity2018_answers_proxy_factors.csv`
- `serendipity2018_training_proxy_factors.csv`
- `SerenLens_Books_proxy_factors.csv`
- `SerenLens_Movies_proxy_factors.csv`

Run this step in a fresh output directory. To reuse the original embeddings, place the corresponding `*_mapping.json`, `*_emb_user.npy`, and `*_emb_item.npy` files under `outputs/proxy_factors/lightgcn/<dataset>/`, then run `TRAIN_LIGHTGCN=false bash scripts/run_proxy_factor_pipeline.sh`. To use existing calibrated proxy annotations directly for SAFA, provide the four CSVs above and `proxy_factor_calibration.json` in `outputs/proxy_factors/`. Freshly trained embeddings can produce different scores and fitted pair thresholds across software and hardware environments.

## 4. Build the SAFA datasets

~~~bash
bash scripts/run_proxy_evidence_pipeline.sh
bash scripts/build_stage1_pointwise_data.sh
bash scripts/build_stage1_pairwise_data.sh
~~~

Keep the same LightGCN embeddings under `outputs/proxy_factors/lightgcn/` for evidence generation. If you have the original evidence CSVs, you can place them in `outputs/proxy_evidence/` and start with the pointwise builder.

The builders use up to 20 history items, split by user with seed 42, and fit pair-selection thresholds on training rows. The artifacts in `outputs/stage1_data/` include `{train,validation,test}.jsonl`, `{train,validation,test}_pairs.jsonl`, `split_manifest.json`, and `pairwise_manifest.json`. The reference pointwise counts are:

| Dataset ID | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `serendipity2018` | 1,690 | 188 | 255 |
| `SerenLens_Books` | 216,589 | 24,712 | 23,736 |
| `SerenLens_Movies` | 62,957 | 5,779 | 6,230 |

The original proxy scores produced 245,550 training pairs across the three datasets.

## 5. Train SAFA

Set `BASE_MODEL` to the path of your local checkpoint. The three commands train separate SAFA models with the camera-ready main-run settings.

~~~bash
BASE_MODEL=../models/Llama-3-8b

python -m src.safr_v2.train_stage1 --base_model "$BASE_MODEL" \
  --dataset_filter serendipity2018 --output_dir outputs/stage1_sft_v2/serendipity2018 \
  --use_lora --load_in_4bit --gradient_checkpointing

python -m src.safr_v2.train_stage1 --base_model "$BASE_MODEL" \
  --dataset_filter SerenLens_Books --output_dir outputs/stage1_sft_v2/SerenLens_Books \
  --point_batch_size 4 --pair_batch_size 2 --eval_batch_size 2 \
  --gradient_accumulation_steps 2 --eval_steps 1500 --save_steps 1500 --max_eval_batches 50 \
  --use_lora --load_in_4bit --gradient_checkpointing

python -m src.safr_v2.train_stage1 --base_model "$BASE_MODEL" \
  --dataset_filter SerenLens_Movies --output_dir outputs/stage1_sft_v2/SerenLens_Movies \
  --point_batch_size 4 --pair_batch_size 2 --eval_batch_size 2 \
  --gradient_accumulation_steps 2 --eval_steps 1500 --save_steps 1500 --max_eval_batches 50 \
  --use_lora --load_in_4bit --gradient_checkpointing
~~~

The trainer defaults to seed 42, a maximum of 10,000 optimizer steps, 1,024 tokens, and BF16 compute. Each run saves the highest validation serendipity F1 checkpoint in `best_model/` and the resolved settings in `run_config.json`.

## 6. Export SAFA annotations

Use the same base model and the `best_model/` checkpoint for each dataset.

~~~bash
for dataset in serendipity2018 SerenLens_Books SerenLens_Movies; do
  python -m src.safr_v2.infer_factors --base_model "$BASE_MODEL" \
    --dataset_filter "$dataset" --data_dir outputs/stage1_data \
    --model_dir "outputs/stage1_sft_v2/$dataset/best_model" \
    --output_dir "outputs/safa_annotations/$dataset" \
    --splits train validation test --load_in_4bit
done
~~~

Each split produces a `*_factor_scores.csv` with sample IDs, six SAFA scores under `stage1_*`, and the matching proxy scores under `proxy_*`. Use `--splits test` to export only the held-out split.

## Code layout

- `src/proxy_factors/` trains the annotation embeddings, computes and calibrates proxy scores, and assembles proxy evidence.
- `src/safr_stage1/` builds datasets and supplies shared model and training code.
- `src/safr_v2/` implements the camera-ready SAFA model and its training and annotation entry points.
- `scripts/` contains the existing pipeline commands and the Serendipity-2018 label preparation script reused from the authors' AgentRec workspace.
