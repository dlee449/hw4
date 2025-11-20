#!/bin/bash
#SBATCH --job-name=hw4_ablation_final
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --array=0-8
#SBATCH --output=/scratch/dhl9434/hw4/logs/ablation_final_%a.out

set -euo pipefail

# Define freeze settings; default to encoder=3, decoder=0 unless overridden.
: "${FREEZE_ENCODER_LAYERS:=3}"
: "${FREEZE_DECODER_LAYERS:=0}"

# Combinations ablate one knob at a time around the observed best run.
# Format per entry: LABEL_SMOOTHING WEIGHT_DECAY LEARNING_RATE WARMUP_EPOCHS EXP_NAME
EXPERIMENTS=(
  # Baseline: matches the run that hit ~0.45 F1 around epoch 7
  "0.10 0.01 5e-4 1 base"

  # Learning-rate sweep (halve / double)
  "0.10 0.01 2.5e-4 1 lr_half"
  "0.10 0.01 1e-3 1 lr_double"

  # Warmup sweep (0 vs 2 epochs)
  "0.10 0.01 5e-4 0 warmup_0"
  "0.10 0.01 5e-4 2 warmup_2"

  # Weight-decay sweep (off vs stronger regularization)
  "0.10 0.0 5e-4 1 wd_off"
  "0.10 0.05 5e-4 1 wd_high"

  # Label-smoothing sweep (off vs stronger)
  "0.0 0.01 5e-4 1 ls_0"
  "0.2 0.01 5e-4 1 ls_20"
)

read LABEL_SMOOTHING WEIGHT_DECAY LEARNING_RATE WARMUP_EPOCHS EXP_NAME <<< "${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}"

singularity exec --bind /scratch --nv \
  --overlay /scratch/dhl9434/overlay-25GB-500K.ext3:ro \
  /scratch/dhl9434/ubuntu-20.04.3.sif \
  bash -lc "source /ext3/miniconda3/etc/profile.d/conda.sh && conda activate nlp_env && cd /scratch/dhl9434/hw4/hw4-code/part-2-code && python train_t5.py --finetune \
  --freeze_encoder_layers $FREEZE_ENCODER_LAYERS \
  --freeze_decoder_layers $FREEZE_DECODER_LAYERS \
  --learning_rate $LEARNING_RATE \
  --scheduler_type cosine \
  --num_warmup_epochs $WARMUP_EPOCHS \
  --max_n_epochs 10 \
  --batch_size 16 \
  --test_batch_size 16 \
  --weight_decay $WEIGHT_DECAY \
  --label_smoothing $LABEL_SMOOTHING \
  --num_beams 5 \
  --no_repeat_ngram_size 7 \
  --patience_epochs 4 \
  --experiment_name $EXP_NAME"
