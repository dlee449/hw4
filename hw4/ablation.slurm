#!/bin/bash
#SBATCH --job-name=hw4_ablation_3+3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --array=0-2
#SBATCH --output=/scratch/dhl9434/hw4/logs/ablation_3+3_%a.out

set -euo pipefail


EXPERIMENTS=(
  "4 0 4_0"
  "3 1 3_1"
  "2 0 2_0"
)

read FREEZE_ENC FREEZE_DEC EXP_NAME <<< "${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"

singularity exec --bind /scratch --nv \
  --overlay /scratch/dhl9434/overlay-25GB-500K.ext3:ro \
  /scratch/dhl9434/ubuntu-20.04.3.sif \
  bash -lc "source /ext3/miniconda3/etc/profile.d/conda.sh && conda activate nlp_env && cd /scratch/dhl9434/hw4/hw4-code/part-2-code && python train_t5.py --finetune \
  --freeze_encoder_layers $FREEZE_ENC \
  --freeze_decoder_layers $FREEZE_DEC \
  --learning_rate 5e-4 \
  --scheduler_type cosine \
  --num_warmup_epochs 1 \
  --max_n_epochs 15 \
  --batch_size 16 \
  --test_batch_size 16 \
  --weight_decay 0.01 \
  --label_smoothing 0.1 \
  --num_beams 5 \
  --no_repeat_ngram_size 7 \
  --patience_epochs 2 \
  --experiment_name $EXP_NAME"
