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

REASONER_MODEL="${REASONER_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
WEAVER_MODEL="${WEAVER_MODEL:-${REASONER_MODEL}}"
TRIGGER_MODEL="${TRIGGER_MODEL:-${REASONER_MODEL}}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

DATASET_NAME="triviaqa"

MAX_PROMPT_AUG_NUM="${MAX_PROMPT_AUG_NUM:-8}"
MAX_INFERENCE_AUG_NUM="${MAX_INFERENCE_AUG_NUM:-3}"
PROMPT_LATENTS_LEN="${PROMPT_LATENTS_LEN:-8}"
INFERENCE_LATENTS_LEN="${INFERENCE_LATENTS_LEN:-8}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-[q_proj,v_proj]}"

LOAD_WEAVER_PATH="${LOAD_WEAVER_PATH:?Set LOAD_WEAVER_PATH to the trained Stage-1 Weaver checkpoint directory}"

BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_GENERATIONS="${NUM_GENERATIONS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"

python -m accelerate.commands.launch \
    --config_file=configs/zero2.yaml \
    --num_processes="${NUM_GPUS}" \
    --main_process_port="${MAIN_PROCESS_PORT}" \
    main.py \
    --cfg-path "configs/latent_memory/${DATASET_NAME}.yaml" \
    --options \
    model.model_name "${REASONER_MODEL}" \
    model.attn_implementation "${ATTN_IMPL}" \
    model.load_model_path "${LOAD_WEAVER_PATH}" \
    model.max_prompt_aug_num "${MAX_PROMPT_AUG_NUM}" \
    model.max_inference_aug_num "${MAX_INFERENCE_AUG_NUM}" \
    model.weaver.model_name "${WEAVER_MODEL}" \
    model.weaver.prompt_latents_len "${PROMPT_LATENTS_LEN}" \
    model.weaver.inference_latents_len "${INFERENCE_LATENTS_LEN}" \
    model.weaver.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.model_name "${TRIGGER_MODEL}" \
    model.trigger.lora_config.target_modules "${LORA_TARGET_MODULES}" \
    model.trigger.active True \
    dataset.mode grpo \
    run.mode train \
    run.train_weaver False \
    run.train_trigger True \
    run.train_trigger_method grpo \
    run.trigger.grpo.per_device_train_batch_size "${BATCH_SIZE}" \
    run.trigger.grpo.per_device_eval_batch_size "${BATCH_SIZE}" \
    run.trigger.grpo.num_generations "${NUM_GENERATIONS}" \
    run.trigger.grpo.gradient_accumulation_steps "${GRAD_ACCUM}" \
    run.trigger.grpo.learning_rate "${LEARNING_RATE}" \
    run.trigger.grpo.num_train_epochs "${NUM_EPOCHS}" \
    run.trigger.grpo.max_prompt_length 4096 \
    run.trigger.grpo.max_completion_length 512 \
    run.trigger.grpo.bf16 True \
    run.interaction.max_turns 5 \
    run.interaction.max_prompt_length 4096 \
    run.interaction.max_response_length 512 \
    run.interaction.max_obs_length 512
