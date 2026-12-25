#!/bin/bash

set -euo pipefail

export DEBUG_MODE="${DEBUG_MODE:-false}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29508}"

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
TRIGGER_ACTIVE="${TRIGGER_ACTIVE:-False}"

DATASET_NAME="kodcode"
SEED="${SEED:-42}"

# Ensure evaluation uses the built-in strictly disjoint seed=42 KodCode test split (2,000 items)
unset MEMGEN_SFT_TRAIN MEMGEN_SFT_VALID

MAX_PROMPT_AUG_NUM=1
MAX_INFERENCE_AUG_NUM=5
PROMPT_LATENTS_LEN=4
INFERENCE_LATENTS_LEN=4
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-[q_proj,v_proj]}"

BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-6144}"
LOAD_MODEL_PATH="${LOAD_MODEL_PATH:?Set LOAD_MODEL_PATH to the trained Weaver checkpoint directory}"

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
    model.load_model_path "${LOAD_MODEL_PATH}" \
    model.max_prompt_aug_num "${MAX_PROMPT_AUG_NUM}" \
    model.max_inference_aug_num "${MAX_INFERENCE_AUG_NUM}" \
    model.weaver.model_name "${WEAVER_MODEL}" \
    model.weaver.prompt_latents_len "${PROMPT_LATENTS_LEN}" \
    model.weaver.inference_latents_len "${INFERENCE_LATENTS_LEN}" \
    model.weaver.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.model_name "${TRIGGER_MODEL}" \
    model.trigger.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.active "${TRIGGER_ACTIVE}" \
    run.mode evaluate \
    run.interaction.batch_size "${BATCH_SIZE}" \
    run.interaction.temperature 0.0 \
    run.interaction.max_prompt_length "${MAX_PROMPT_LENGTH}" \
    run.interaction.max_response_length "${MAX_RESPONSE_LENGTH}"
