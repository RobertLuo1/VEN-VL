#!/usr/bin/env bash
# Reference arguments from the released checkpoint's final SFT stage.
# Supply a compatible research trainer and the aligned stage input checkpoint.
set -euo pipefail

if [[ ${1:-} == --help ]]; then
    echo "Set TRAIN_ENTRYPOINT, ALIGNED_CHECKPOINT, TRAIN_DATA and OUTPUT_DIR."
    echo "Pass trainer-specific data, launcher and distributed options as arguments."
    exit 0
fi

: "${TRAIN_ENTRYPOINT:?Set to /path/to/compatible/train_mem.py}"
: "${ALIGNED_CHECKPOINT:?Set to /path/to/aligned_checkpoint}"
: "${TRAIN_DATA:?Set to /path/to/training_data.yaml}"
: "${OUTPUT_DIR:?Set to /path/to/output}"

exec "${PYTHON:-python}" "$TRAIN_ENTRYPOINT" \
    --model_name_or_path "$ALIGNED_CHECKPOINT" \
    --data_path "$TRAIN_DATA" \
    --output_dir "$OUTPUT_DIR" \
    --version qwen_2 \
    --multi_encoder True \
    --vision_tower 'clip336;radio-H-384-anyres' \
    --mm_projector_type 'pixelshuffle;pixelshuffle' \
    --mm_tunable_parts mm_vision_tower,mm_mlp_adapter,mm_language_model \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio anyres_max_9 \
    --image_grid_pinpoints '(1x1),...,(6x6)' \
    --mm_patch_merge_type spatial_unpad \
    --model_max_length 8192 \
    --token_pre_merge True \
    --moe_enable True \
    --moe_mode second_half \
    --num_experts 16 \
    --top_k_experts 4 \
    --copy_n 2 \
    --ep_size 1 \
    --use_tutel False \
    --router_aux_loss_coef 0.001 \
    --token_split after_14 \
    --token_drop True \
    --token_drop_rate 0.1 \
    --token_pickup False \
    --token_reconstruction True \
    --token_rec_loss_coef 0.05 \
    --learning_rate 2e-5 \
    --mm_vision_tower_lr 1e-6 \
    "$@"
