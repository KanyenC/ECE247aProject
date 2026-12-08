#!/bin/bash
# Frame-rate (hop length) ablation: all four architectures at STFT hops 32 and 48.
# Hop 16 (the repository default) is the architecture-comparison run of each model.
#
# Protocol: repository defaults (optimizer, LR schedule, batch size, augmentation),
# seed 1501 (config/base.yaml), single_user split, 40 epochs; only
# logspec.hop_length changes. The best-validation checkpoint is tested once with
# scripts/eval_test_lowmem.py. For the Transformer, test chunks are set to one
# training window (5 s = 3.376 s + 0.8 s of context per side), which equals its
# default 311-frame chunk at hop 16.
#
# Models: tds_conv_ctc (TDS baseline), tds_conv_gru_ctc (CNN+GRU),
#         cnn_vanilla_rnn_ctc (CNN+vanilla RNN), transformer_ctc (Transformer).
#
# Usage (from the repository root): bash scripts/hop_ablation.sh [output_dir]
set -eu
OUT=${1:-hop_ablation_runs}
for hop in 32 48; do
  for model in tds_conv_ctc tds_conv_gru_ctc cnn_vanilla_rnn_ctc transformer_ctc; do
    run=$OUT/${model}_hop${hop}
    # num_workers=1 and skipping the in-training test step match our runs on a
    # small VM; the test set is evaluated below instead.
    python -m emg2qwerty.train model=$model logspec.hop_length=$hop \
        trainer.max_epochs=40 num_workers=1 +trainer.limit_test_batches=0 \
        hydra.run.dir=$run
    ckpt=$(ls $run/checkpoints/epoch=*.ckpt | head -1)   # best-validation checkpoint
    extra=""
    [ $model = transformer_ctc ] && extra="--chunk-sec 3.376 --context-sec 0.8"
    python scripts/eval_test_lowmem.py "$ckpt" $extra | tee $run/test_metrics.txt
  done
done
