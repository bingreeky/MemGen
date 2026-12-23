from trl import GRPOTrainer, GRPOConfig
from trl.data_utils import maybe_apply_chat_template 
from trl.models import unwrap_model_for_generation, create_reference_model   
from trl.trainer.utils import selective_log_softmax
from transformers import (
    PreTrainedModel, 
    PreTrainedTokenizerBase, 
    TrainerCallback
)
from peft import PeftConfig

from typing import Union, Callable, Optional, Any
from contextlib import nullcontext
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import Dataset
from accelerate.utils import gather_object

from data.base_env import DynamicEnv
from interactions.base_interaction import InteractionDataProto, InteractionManager
from interactions.tensor_utils import TensorHelper, TensorConfig

from memgen.trainer.utils import (
    nanstd, 
    nanmax, 
    nanmin, 
    generate_position_ids
)
from memgen.model.modeling_memgen import MemGenModel

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

class TriggerGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        model: MemGenModel,
        processing_class: PreTrainedTokenizerBase,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        args: Optional[GRPOConfig] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional[PeftConfig] = None,
        generation_config=None,
        env_class=None,
        env_main_config=None,
        generation_manager: Optional[InteractionManager] = None,
    ):        
        # NOTE - Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        # With beta != 0 the parent would rebuild a reference copy of the whole model from its
        # name, which a MemGen model does not have. Skip that; a Trigger-only reference is built below.
        beta, args.beta = args.beta, 0.0
        super().__init__(
            model=model,
            args=args,
            reward_funcs=reward_funcs,
            reward_processing_classes=reward_processing_classes,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config
        )
        args.beta = self.beta = beta

        # If PEFT configuration is not provided, create a reference model based on the initial model.
        if self.beta != 0.0:
            ref_model = create_reference_model(model.trigger)
            self.ref_model = self.accelerator.prepare_model(ref_model, evaluation_mode=True)
        self.env_class = env_class
        self.env_main_config = env_main_config
        self.generation_manager = generation_manager
        if generation_config is not None:
            self.generation_config = generation_config
        elif generation_manager is not None:
            self.generation_config = generation_manager.generation_config
        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=self.processing_class.pad_token_id,
            max_prompt_length=self.max_prompt_length,
            max_obs_length=None,
            max_start_length=None
        ))

    def _is_multiturn(self) -> bool:
        return (
            self.env_class is not None
            and isinstance(self.env_class, type)
            and issubclass(self.env_class, DynamicEnv)
        )

    def _build_multiturn_envs(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> tuple[list[list[dict]], list]:
        init_messages, envs = [], []
        for task_config in inputs:
            env: DynamicEnv = self.env_class(self.env_main_config)
            system_prompt, init_user_prompt = env.set_env(task_config)
            init_messages.append(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": init_user_prompt},
                ]
            )
            envs.append(env)
        return init_messages, envs
    
    def _set_signature_columns_if_needed(self):
        # NOTE - If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In LatentProcessorSFTTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        pass   

    def _get_per_token_logps(
        self, 
        model, 
        input_ids: torch.LongTensor, 
        attention_mask: torch.LongTensor, 
        augmentation_mask: torch.LongTensor
    ) -> torch.Tensor:
        prompt_len = attention_mask.size(1) - augmentation_mask.size(1)
        
        assert input_ids.shape == attention_mask.shape
        position_ids = generate_position_ids(attention_mask)
        trigger = getattr(model, "trigger", None)
        if trigger is None:
            trigger = getattr(getattr(model, "module", model), "trigger", model)  # bare Trigger or wrapped model
        augmentation_logits = trigger(
            input_ids=input_ids, 
            attention_mask=attention_mask,
            position_ids=position_ids
        )
        # Decisions were sampled from softmax(logits / T); score them under the same distribution.
        clipped_logits = augmentation_logits[:, prompt_len - 1 : -1] / self.temperature
        assert clipped_logits.shape[:-1] == augmentation_mask.shape
        
        temp_mask = augmentation_mask.clone()
        augmentation_invalid_mask = (temp_mask == -100)
        
        temp_mask[augmentation_invalid_mask] = 0 
        logps = selective_log_softmax(clipped_logits, temp_mask)
        logps = logps.masked_fill(augmentation_invalid_mask, 0.0)

        return logps
    
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        invalid_augmentation_id = -100
        is_multiturn = self._is_multiturn()

        if is_multiturn:
            if self.generation_manager is None:
                raise ValueError("Multi-turn TriggerGRPO requires a generation_manager.")
            reward_inputs = [dict(row) for row in inputs]
            init_prompts, envs = self._build_multiturn_envs(reward_inputs)
            prompts = init_prompts
            prompts_text = self.processing_class.apply_chat_template(
                init_prompts, tokenize=False, add_generation_prompt=True
            )
            gen_batch = InteractionDataProto()
            gen_batch.no_tensor_batch["init_prompts"] = init_prompts
            gen_batch.no_tensor_batch["envs"] = envs
            for row, env in zip(reward_inputs, envs):
                row["envs"] = env

            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            ) as unwrapped_model:
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled
                    else nullcontext()
                ), self.accelerator.autocast():
                    self.generation_manager.actor_rollout_wg = unwrapped_model
                    final_gen_batch_output = self.generation_manager.run_agent_loop(gen_batch=gen_batch)

            prompt_ids = final_gen_batch_output.batch["prompts"].to(device)
            prompt_mask = final_gen_batch_output.batch["prompt_mask"].to(device)
            completion_ids = final_gen_batch_output.batch["responses"].to(device)
            completion_attention_mask = final_gen_batch_output.batch["completion_attention_mask"].to(device)
            completion_mask = final_gen_batch_output.batch["completion_mask"].to(device)
            augmentation_mask = final_gen_batch_output.batch["augmentation_mask"].to(device)
            prompt_completion_ids = final_gen_batch_output.batch["input_ids"].to(device)
            attention_mask = final_gen_batch_output.batch["attention_mask"].to(device)

            assert prompt_completion_ids.shape == attention_mask.shape
            assert completion_ids.shape == completion_attention_mask.shape == augmentation_mask.shape

            # Ensure padding positions never carry valid trigger decisions
            augmentation_mask = torch.where(
                completion_attention_mask.bool(),
                augmentation_mask,
                torch.full_like(augmentation_mask, invalid_augmentation_id),
            )

            dones = final_gen_batch_output.no_tensor_batch.get("dones")
            if dones is not None:
                terminated_with_eos = torch.tensor(dones, dtype=torch.bool, device=device)
            else:
                terminated_with_eos = (completion_ids == self.processing_class.eos_token_id).any(dim=1)

            if self.mask_truncated_completions:
                truncated_completions = ~terminated_with_eos
                augmentation_mask = torch.where(
                    truncated_completions.unsqueeze(1),
                    torch.full_like(augmentation_mask, invalid_augmentation_id),
                    augmentation_mask,
                )
        else:
            reward_inputs = inputs
            prompts = [x["prompt"] for x in inputs]

            # modified: pop those keys for generation
            batch_gen_keys = []
            if "prompt" in inputs[0]:  # text-based raw prompt
                batch_gen_keys.append("prompt")
            if "tools_kwargs" in inputs[0]:  # tool-integrated     
                batch_gen_keys.append("tools_kwargs")
            if "interaction_kwargs" in inputs[0]:  # interaction args
                batch_gen_keys.append("interaction_kwargs")
            if "agent_name" in inputs[0]:  # agent name
                batch_gen_keys.append("agent_name")    
            if "env" in inputs[0]:  
                batch_gen_keys.append("env")
            
            # build generation batch
            gen_batch = InteractionDataProto()
            for key in batch_gen_keys:  
                gen_batch.no_tensor_batch[key] = [x[key] for x in inputs]
            
            prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
            prompt_inputs = self.processing_class(
                text=prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
            )
                   
            prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
            if self.max_prompt_length is not None:
                prompt_ids = prompt_ids[:, -self.max_prompt_length :]
                prompt_mask = prompt_mask[:, -self.max_prompt_length :]

            gen_batch.batch["input_ids"] = prompt_ids.to(device) 
            gen_batch.batch["attention_mask"] = prompt_mask.to(device)

            # Regular generation path
            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            ) as unwrapped_model:
                # Roll out under the same mixed precision as the training forward pass; outside it the
                # fp32 trainable parameters (projections, Trigger head) meet bf16 activations.
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled
                    else nullcontext()
                ), self.accelerator.autocast():
                    prompt_ids = gen_batch.batch["input_ids"]
                    prompt_mask = gen_batch.batch["attention_mask"]
                    prompt_completion_ids, augmentation_mask = unwrapped_model.generate(
                        prompt_ids, prompt_mask, generation_config=self.generation_config, return_augmentation_mask=True
                    )
                    # Compute prompt length and extract completion ids
                    prompt_length = prompt_ids.size(1)
                    prompt_ids = prompt_completion_ids[:, :prompt_length]
                    completion_ids = prompt_completion_ids[:, prompt_length:]
                    assert completion_ids.shape == augmentation_mask.shape
                
                # Mask everything after the first EOS token
                is_eos = completion_ids == self.processing_class.eos_token_id
                eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
                eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
                sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
                completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()  
                completion_ids = torch.where(
                    completion_mask.bool(),                
                    completion_ids,                          
                    torch.full_like(completion_ids, self.processing_class.eos_token_id) 
                )
                
                augmentation_valid_mask = completion_mask * (augmentation_mask != invalid_augmentation_id)
                augmentation_mask = torch.where(
                    augmentation_valid_mask.bool(),         
                    augmentation_mask,                 
                    torch.full_like(augmentation_mask, invalid_augmentation_id)  
                )
            
            # If a truncation-based output strategy is used, 
            # then for any sequence that has not generated an EOS token, its loss will be ignored during computation.
            if self.mask_truncated_completions:
                truncated_completions = ~is_eos.any(dim=1)
                completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()
            
            completion_attention_mask = completion_mask
            terminated_with_eos = is_eos.any(dim=1)
            # Concatenate prompt_mask with completion_mask for logit computation
            attention_mask = torch.cat([prompt_mask, completion_attention_mask], dim=1)  # (B, P + C)
        
        with torch.no_grad():
            # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
            # old_per_token_logps == per_token_logps, so we can skip it's computation here, and use
            # per_token_logps.detach() instead.
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps:
                old_per_token_logps = self._get_per_token_logps( 
                    self.model.trigger, prompt_completion_ids, attention_mask, augmentation_mask
                )
            else:
                old_per_token_logps = None
            
            # Compute the per-token log probabilities for the reference model
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, prompt_completion_ids, attention_mask, augmentation_mask
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model.trigger, prompt_completion_ids, attention_mask, augmentation_mask
                        )
            else: 
                ref_per_token_logps = None
        
        # Decode the generated completions
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        completions = completions_text

        for i in range(len(reward_inputs)):   
            reward_inputs[i]["augmentation_mask"] = augmentation_mask[i]

        # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]
        rewards_per_func = self._calculate_rewards(reward_inputs, prompts, completions, completion_ids_list)

        if is_multiturn:
            for env in envs:
                if hasattr(env, "close"):
                    env.close()

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )
        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        completion_lengths = completion_mask.sum(1)
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # Log augmentation lengths, mean, min, max
        augmentation_lengths = (augmentation_mask == 1).sum(dim=1)  
        agg_augmentation_lengths = self.accelerator.gather(augmentation_lengths)
        self._metrics[mode]["augmentations/mean_length"].append(agg_augmentation_lengths.float().mean().item())
        self._metrics[mode]["augmentations/min_length"].append(agg_augmentation_lengths.float().min().item())
        self._metrics[mode]["augmentations/max_length"].append(agg_augmentation_lengths.float().max().item())

        # Identify sequences that terminated with EOS and log their lengths
        agg_terminated_with_eos = self.accelerator.gather(terminated_with_eos)
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())
        
        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())

        # Log prompt and completion texts
        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        output_dict = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "augmentation_mask": augmentation_mask,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
        }
        if is_multiturn:
            output_dict["completion_attention_mask"] = completion_attention_mask
        return output_dict

    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        completion_attention_mask = inputs.get("completion_attention_mask", completion_mask)
        augmentation_mask = inputs["augmentation_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_attention_mask], dim=1)

        per_token_logps = self._get_per_token_logps(model, input_ids, attention_mask, augmentation_mask)
        
        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
        # old_per_token_logps == per_token_logps, so we can skip it's computation
        # (see _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl
        
        augmentation_valid_mask = (augmentation_mask != -100)
        valid_count = augmentation_valid_mask.sum().clamp(min=1.0)
        if self.loss_type == "grpo":
            loss = ((per_token_loss * augmentation_valid_mask).sum(-1) / augmentation_valid_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * augmentation_valid_mask).sum() / valid_count
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * augmentation_valid_mask).sum() / (augmentation_valid_mask.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        if self.beta != 0.0:
            mean_kl = (per_token_kl * augmentation_valid_mask).sum() / valid_count
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * augmentation_valid_mask).sum() / valid_count
        high_clip = (is_high_clipped * augmentation_valid_mask).sum() / valid_count
        clip_ratio = (is_region_clipped * augmentation_valid_mask).sum() / valid_count

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss