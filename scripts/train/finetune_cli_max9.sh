#!/bin/bash
# Main training script for CLI model

NUM_GPUS=${NUM_GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-256}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
NUM_MACHINES=${NUM_MACHINES:-1}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / NUM_GPUS / NUM_MACHINES))
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-'127.0.0.1'}
MASTER_PORT=${MASTER_PORT:-34230}
echo "NUM_MACHINES: "${NUM_MACHINES}
echo "RANK: "${RANK}
echo "MASTER_ADDR: "${MASTER_ADDR}
echo "MASTER_PORT: "${MASTER_PORT}
echo "NUM_GPUS: "${NUM_GPUS}
echo "BATCH_SIZE: "${BATCH_SIZE}
echo "GRADIENT_ACC: "${GRADIENT_ACC}

export PYTHONPATH=./llava/model/multimodal_encoder:${PYTHONPATH}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export NCCL_IB_TIMEOUT=22
export NCCL_TIMEOUT=5400
export TORCH_NCCL_AVOID_RECORD_STREAMS="1"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
PROMPT_VERSION=qwen

PRETRAINED_VLM_MODEL_PATH=${PRETRAINED_VLM_MODEL_PATH:-"./pretrained_models/lmms-lab"}
PRETRAINED_VISION_MODEL_PATH=${PRETRAINED_VISION_MODEL_PATH:-"./pretrained_models/vision/"}
OUTPUT_PATH=${OUTPUT_PATH:-"./output/CLI"}

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib/
export WANDB_DIR=$OUTPUT_PATH/finetune/${SAVE_NAME}
export WANDB_MODE=offline

LLM_VERSION="Qwen/Qwen2-7B-Instruct"
LLM_VERSION_CLEAN="${LLM_VERSION//\//_}"
VISION_MODEL_VERSION="google/siglip-so400m-patch14-384-new/"
VISION_MODEL_VERSION_CLEAN="${VISION_MODEL_VERSION//\//_}"

############### Pretrain ################

echo "SAVE_NAME: ${SAVE_NAME}"

############### Finetune ################

# Stage 2
PROMPT_VERSION="qwen_1_5"
RUN_NAME=${SAVE_NAME}
PREV_STAGE_CHECKPOINT=${PRETRAINED_VLM_MODEL_PATH}"/${PRETRAIN_VLM_MODEL}/"
echo "PREV_STAGE_CHECKPOINT: ${PREV_STAGE_CHECKPOINT}"
echo "MID_RUN_NAME: ${RUN_NAME}"

ACCELERATE_CPU_AFFINITY=1 torchrun \
    --nproc_per_node="${NUM_GPUS}" --nnodes="${NUM_MACHINES}" \
    --node_rank="${RANK}" --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
    llava/train/train_mem.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path $PREV_STAGE_CHECKPOINT \
    --version $PROMPT_VERSION \
    --data_path $DATA_PATH \
    --image_folder ${IMAGE_FOLDER:-"./dataset/LLaVA-OneVision-Images/"} \
    --video_folder ${VIDEO_FOLDER:-"./dataset/LLaVA-OneVision-Images/"} \
    --mm_tunable_parts="mm_vision_tower,mm_mlp_adapter,mm_language_model" \
    --mm_vision_tower_lr=2e-6 \
    --vision_tower ${PRETRAINED_VISION_MODEL_PATH}/${VISION_MODEL_VERSION} \
    --mm_projector_type ${PROJECTOR_NAME} \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio anyres_max_9 \
    --image_grid_pinpoints  "(1x1),...,(6x6)" \
    --mm_patch_merge_type spatial_unpad \
    --bf16 True \
    --run_name $RUN_NAME \
    --output_dir ${OUTPUT_PATH}/finetune/${SAVE_NAME}/ \
    --num_train_epochs 5 \
    --per_device_train_batch_size ${PER_DEVICE_BATCH_SIZE} \
    --gradient_accumulation_steps ${GRADIENT_ACC} \
    --per_device_eval_batch_size 1 \
    --evaluation_strategy "steps" \
    --save_strategy "steps" \
    --validation_split_percentage 0.01 \
    --early_stopping_patience 3 \
    --early_stopping_min_epochs 2 \
    --save_steps 10 \
    --eval_steps 10 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 32768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 1 \
    --lazy_preprocess True \
    --report_to wandb \
    --torch_compile True \
    --torch_compile_backend "inductor" \
    --dataloader_drop_last True \
    --frames_upbound 32
exit 0;
