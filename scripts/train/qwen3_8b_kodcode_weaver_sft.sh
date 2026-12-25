#!/bin/bash

set -euo pipefail

export DEBUG_MODE="${DEBUG_MODE:-false}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29507}"

NUM_GPUS=$(echo "${CUDA_VISIBLE_DEVICES}" | tr ',' '\n' | wc -l | tr -d ' ')
echo "Using ${NUM_GPUS} GPU(s): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_ASYNC_DISABLE="${NCCL_ASYNC_DISABLE:-1}"

REASONER_MODEL="${REASONER_MODEL:-Qwen/Qwen3-8B}"
WEAVER_MODEL="${WEAVER_MODEL:-${REASONER_MODEL}}"
TRIGGER_MODEL="${TRIGGER_MODEL:-${REASONER_MODEL}}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

DATASET_NAME="kodcode"
SEED="${SEED:-42}"

# Ensure training uses the built-in strictly disjoint seed=42 KodCode split (7,000 / 1,000 / 2,000)
unset MEMGEN_SFT_TRAIN MEMGEN_SFT_VALID

MAX_PROMPT_AUG_NUM=1
MAX_INFERENCE_AUG_NUM=5
PROMPT_LATENTS_LEN=4
INFERENCE_LATENTS_LEN=4
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-[q_proj,v_proj]}"

BATCH_SIZE="${BATCH_SIZE:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
LEARNING_RATE="${LEARNING_RATE:-2e-5}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
MAX_LENGTH="${MAX_LENGTH:-2048}"

python -m accelerate.commands.launch \
    --config_file=configs/zero2.yaml \
    --num_processes="${NUM_GPUS}" \
    --main_process_port="${MAIN_PROCESS_PORT}" \
    main.py \
    --cfg-path "configs/latent_memory/${DATASET_NAME}.yaml" \
    --options \
    run.seed "${SEED}" \
    model.model_name "${REASONER_MODEL}" \
    model.attn_implementation "${ATTN_IMPL}" \
    model.load_model_path null \
    model.max_prompt_aug_num "${MAX_PROMPT_AUG_NUM}" \
    model.max_inference_aug_num "${MAX_INFERENCE_AUG_NUM}" \
    model.weaver.model_name "${WEAVER_MODEL}" \
    model.weaver.prompt_latents_len "${PROMPT_LATENTS_LEN}" \
    model.weaver.inference_latents_len "${INFERENCE_LATENTS_LEN}" \
    model.weaver.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.model_name "${TRIGGER_MODEL}" \
    model.trigger.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.active False \
    dataset.mode sft \
    run.mode train \
    run.train_weaver True \
    run.train_weaver_method sft \
    run.train_trigger False \
    run.weaver.sft.num_train_epochs "${NUM_EPOCHS}" \
    run.weaver.sft.learning_rate "${LEARNING_RATE}" \
    run.weaver.sft.max_length "${MAX_LENGTH}" \
    run.weaver.sft.per_device_train_batch_size "${BATCH_SIZE}" \
    run.weaver.sft.per_device_eval_batch_size "${BATCH_SIZE}" \
    run.weaver.sft.gradient_accumulation_steps "${GRAD_ACCUM}" \
    run.weaver.sft.gradient_checkpointing True \
    run.weaver.sft.assistant_only_loss False \
    run.weaver.sft.bf16 True
