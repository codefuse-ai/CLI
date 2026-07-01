
NUM_GPUS=${NUM_GPUS:-8}
BATCH_SIZE=${BATCH_SIZE:-64}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
NUM_MACHINES=${NUM_MACHINES:-1}
GRADIENT_ACC=$((BATCH_SIZE / PER_DEVICE_BATCH_SIZE / NUM_GPUS / NUM_MACHINES))
RANK=${RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-'127.0.0.1'}
MASTER_PORT=${MASTER_PORT:-34229}
echo "NUM_MACHINES: "${NUM_MACHINES}
echo "RANK: "${RANK}
echo "MASTER_ADDR: "${MASTER_ADDR}
echo "MASTER_PORT: "${MASTER_PORT}
echo "NUM_GPUS: "${NUM_GPUS}
echo "BATCH_SIZE: "${BATCH_SIZE}
echo "GRADIENT_ACC: "${GRADIENT_ACC}

export EVAL_DATASET_PATH="./dataset"
export PYTHONPATH=./llava/model/multimodal_encoder:${PYTHONPATH}
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export NCCL_IB_TIMEOUT=22
export NCCL_TIMEOUT=5400


ACCELERATE_CPU_AFFINITY=1 torchrun \
--nproc_per_node="${NUM_GPUS}" --nnodes="${NUM_MACHINES}" \
--node_rank="${RANK}" --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT}" \
llava/eval/model_lmms_eval.py \
--model-path  ${SAVE_PATH} \
--task_list ${EVAL_TASK_LIST} \
--output_path ${EVAL_OUTPUT_PATH} \
--show_config \
--log_samples \