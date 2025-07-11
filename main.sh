#!/bin/bash

DATASET="imagenetc"
SEVERITIES="[0,1,2,3,4,5]"

# TTA_METHODS=(source tent sar shot)
TTA_METHODS=(tent)

LOSS_PROXY="max_class_prob"  # Options: max_class_prob, energy, entropy, min_proto_dist
LOSS_TYPE="0_1_loss"  # Options: 0_1_loss, brier_score
CALIB_PROC="max_f1"  # Options: max_f1, jpmorgan

SAVE_PATH="./results"
DATA_DIR="TODO"     # e.g. DATA_DIR="~/imagenet_data/data_val/data"
CKPT_DIR="TODO"     # e.g. CKPT_DIR="~/imagenet_models"

echo "DATASET: $DATASET, LOSS_PROXY: $LOSS_PROXY, LOSS_TYPE: $LOSS_TYPE, CALIB_PROC: $CALIB_PROC"

# seed_values=($(seq 10 11))
seed_values=($(seq 12 14))
for method in "${TTA_METHODS[@]}"; do
    if [ "$method" == "source" ]; then
        CONT_CALIB=False
    else
        CONT_CALIB=True
    fi
    for seed in "${seed_values[@]}"; do
        python monitor.py --cfg cfgs/${DATASET}/"$method".yaml \
            RUN_NAME _"$LOSS_TYPE"_"$LOSS_PROXY"_"$CALIB_PROC" \
            MONITORING.ERROR_DIST expectation \
            MONITORING.E "$LOSS_TYPE" \
            MONITORING.E_HAT "$LOSS_PROXY" \
            MONITORING.CONT_CALIB $CONT_CALIB \
            MONITORING.CALIB_SIZE 1000 \
            MONITORING.CALIB_PROC "$CALIB_PROC" \
            MONITORING.CONT_CALIB_PROC "$CALIB_PROC" \
            CORRUPTION.SEVERITY "$SEVERITIES" \
            CORRUPTION.TYPE "[\"gaussian_noise\"]" \
            MONITORING.CALIB_SEED "$seed" \
            RNG_SEED "$seed" \
            TEST.SAVE True \
            SAVE_PATH "$SAVE_PATH/$seed" \
            OPTIM.LR 0.001 \
            DATA_DIR "$DATA_DIR" \
            CKPT_DIR "$CKPT_DIR"
    done
done