import json
import logging
import os
import random

from accelerate import Accelerator
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from trl import SFTTrainer, SFTConfig, GRPOConfig
from trl.models import unwrap_model_for_generation

from data import (
    BaseBuilder,
)
from interactions.base_interaction import (
    InteractionConfig,   
    InteractionManager, 
    InteractionDataProto
)
from interactions.singleturn_interaction import SingleTurnInteractionManager
from interactions.multiturn_interaction import MultiTurnInteractionManager

from memgen.model.modeling_memgen import MemGenModel
from memgen.trainer.weaver_grpo_trainer import WeaverGRPOTrainer
from memgen.trainer.trigger_grpo_trainer import TriggerGRPOTrainer
from memgen.utils import (
    StaticEvalRecorder,
    DynamicEvalRecorder,
    create_tensorboard,
    log_trainable_params,
    gather_objects
)


def _load_local_dataset(path: str) -> Dataset:
    """Load a Hugging Face Dataset from a local JSON, JSONL, Parquet, or disk directory."""
    if os.path.isdir(path):
        ds = load_from_disk(path)
        if isinstance(ds, DatasetDict):
            for split_name in ("train", "test", "validation", "valid"):
                if split_name in ds:
                    return ds[split_name]
            return next(iter(ds.values()))
        return ds
    lower = path.lower()
    if lower.endswith(".parquet"):
        return load_dataset("parquet", data_files=path)["train"]
    if lower.endswith(".jsonl"):
        return load_dataset("json", data_files=path)["train"]
    if lower.endswith(".json"):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            return Dataset.from_list(data)
        if isinstance(data, dict):
            for key in ("data", "examples", "tasks", "train"):
                if isinstance(data.get(key), list):
                    return Dataset.from_list(data[key])
        return load_dataset("json", data_files=path)["train"]
    return load_dataset("json", data_files=path)["train"]


class MemGenRunner:

    def __init__(
        self,
        model: MemGenModel,
        data_builder: BaseBuilder,
        config: dict,
        working_dir: str,
    ):  
        # parse configs
        self.config = config
        self.working_dir = working_dir

        self._parse_configs(config.get("run"))  
        
        # parse model
        self.processing_class = model.tokenizer
        self.model = model

        # initialize envs and generation managers
        self.dataset_dict = data_builder.get_dataset_dict()
        self.env_cls = data_builder.get_env_cls()
        self.env = self.env_cls(config.get("dataset"))

        # partition datasets
        self.weaver_train_dataset, self.trigger_train_dataset = self._parse_train_dataset(self.dataset_dict["train"])
        self.weaver_valid_dataset, self.trigger_valid_dataset = self._parse_valid_dataset(self.dataset_dict["valid"])
        self.test_dataset = self.dataset_dict["test"]

        self._apply_env_dataset_overrides()
        
        self.weaver_train_dataset = self._filter_dataset(self.weaver_train_dataset)
        self.trigger_train_dataset = self._filter_dataset(self.trigger_train_dataset)
        self.weaver_valid_dataset = self._filter_dataset(self.weaver_valid_dataset)
        self.trigger_valid_dataset = self._filter_dataset(self.trigger_valid_dataset)
        
        # initialize generation manager
        if self.env_cls.ENV_CARD == "STATIC":
            self.inter_cls = SingleTurnInteractionManager
        elif self.env_cls.ENV_CARD == "DYNAMIC":
            self.inter_cls = MultiTurnInteractionManager
        else: 
            raise ValueError("Unsupported environment type.")
        
        self.generation_manager: InteractionManager = self.inter_cls(
            self.processing_class, self.model, self.interaction_config
        )
    
    def _apply_env_dataset_overrides(self):
        """Apply optional environment-variable overrides for local SFT and eval datasets."""
        dataset_name = self.config.get("dataset", {}).get("name")

        sft_train_path = os.environ.get("MEMGEN_SFT_TRAIN")
        if (
            sft_train_path
            and self.train_weaver
            and self.train_weaver_method == "sft"
            and dataset_name not in ("alfworld", "sciworld", "popqa")
        ):
            sft_ds = _load_local_dataset(sft_train_path)
            sft_valid_path = os.environ.get("MEMGEN_SFT_VALID")
            if sft_valid_path:
                self.weaver_train_dataset = sft_ds
                self.weaver_valid_dataset = _load_local_dataset(sft_valid_path)
            elif len(sft_ds) >= 2:
                val_size = max(1, min(len(sft_ds) - 1, int(len(sft_ds) * 0.1)))
                split = sft_ds.train_test_split(test_size=val_size, shuffle=True, seed=42)
                self.weaver_train_dataset = split["train"]
                self.weaver_valid_dataset = split["test"]
            else:
                self.weaver_train_dataset = sft_ds
                self.weaver_valid_dataset = sft_ds

        sft_cols_env = os.environ.get("MEMGEN_SFT_COLS")
        if sft_cols_env and self.train_weaver and self.train_weaver_method == "sft":
            cols = [c.strip() for c in sft_cols_env.split(",") if c.strip()]
            if cols:
                self.weaver_train_dataset = self.weaver_train_dataset.select_columns(cols)
                self.weaver_valid_dataset = self.weaver_valid_dataset.select_columns(cols)

        test_file = os.environ.get("MEMGEN_TEST_FILE")
        if test_file:
            self.test_dataset = _load_local_dataset(test_file)

        test_shard = os.environ.get("MEMGEN_TEST_SHARD")
        if test_shard:
            parts = test_shard.split("/")
            if len(parts) != 2:
                raise ValueError(f"Invalid MEMGEN_TEST_SHARD={test_shard!r}; expected 'i/n'.")
            shard_idx, num_shards = int(parts[0]), int(parts[1])
            if num_shards <= 0 or not (0 <= shard_idx < num_shards):
                raise ValueError(
                    f"Invalid MEMGEN_TEST_SHARD={test_shard!r}; expected 'i/n' with 0 <= i < n."
                )
            self.test_dataset = self.test_dataset.select(
                range(shard_idx, len(self.test_dataset), num_shards)
            )

        test_limit = os.environ.get("MEMGEN_TEST_LIMIT")
        if test_limit:
            limit = int(test_limit)
            if limit < 0:
                raise ValueError(f"Invalid MEMGEN_TEST_LIMIT={test_limit!r}; expected non-negative integer.")
            self.test_dataset = self.test_dataset.select(range(min(limit, len(self.test_dataset))))

    def _parse_train_dataset(self, train_dataset: Dataset) -> tuple[Dataset, Dataset]:
        # use half size of the datatset to train the trigger
        trigger_trainset_size = min(len(train_dataset) // 3, len(train_dataset))
        rand_indices = random.sample(range(len(train_dataset)), trigger_trainset_size)
        return train_dataset, train_dataset.select(rand_indices)
    
    def _parse_valid_dataset(self, valid_dataset: Dataset) -> tuple[Dataset, Dataset]:

        trigger_validset_size = min(len(valid_dataset) // 3, len(valid_dataset))
        rand_indices = random.sample(range(len(valid_dataset)), trigger_validset_size)
        return valid_dataset, valid_dataset.select(rand_indices)

    def _filter_dataset(self, dataset: Dataset) -> Dataset:
        tokenizer = self.processing_class
        is_search_qa = self.config.get("dataset", {}).get("name") in ("triviaqa", "popqa")

        # Determine max length based on training mode
        max_len = 1024
        if self.train_weaver and self.train_weaver_method == "sft":
            max_len = self.weaver_sft_training_args.max_length
        elif self.train_weaver and self.train_weaver_method == "grpo":
            max_len = self.weaver_grpo_training_args.max_prompt_length
        elif self.train_trigger and self.train_trigger_method == "grpo":
            max_len = self.trigger_grpo_training_args.max_prompt_length
        else:
            raise ValueError("Wrong training mode.")

        # Function to filter out samples exceeding max length
        def filter_func(sample):
            if "prompt" in sample and sample["prompt"] is not None:
                messages = sample["prompt"]
                # Dataset fingerprints serialize this closure. Capture only
                # tokenizer/scalars, never self (which owns the full model).
                if isinstance(messages, str):
                    if is_search_qa:
                        from data.triviaqa.builder import TRIVIAQA_SYSTEM_PROMPT
                        messages = [{"role": "system", "content": TRIVIAQA_SYSTEM_PROMPT},
                                    {"role": "user", "content": messages}]
                        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                    else:
                        prompt = tokenizer.encode(messages, add_special_tokens=False)
                else:
                    prompt = tokenizer.apply_chat_template(messages, tokenize=True)
                return len(prompt) < max_len
            elif "messages" in sample and sample["messages"] is not None:
                conversation = tokenizer.apply_chat_template(sample["messages"][:2], tokenize=True)
                return len(conversation) < max_len
            return True 

        # Apply filtering
        dataset = dataset.filter(filter_func)

        return dataset
    
    # ===== train weaver =====
    def _create_weaver_trainer(self):

        # SFT Trainer
        if self.train_weaver_method == "sft":

            weaver_trainer = SFTTrainer(
                model=self.model,
                args=self.weaver_sft_training_args,
                train_dataset=self.weaver_train_dataset,
                eval_dataset=self.weaver_valid_dataset,
                processing_class=self.processing_class,
            )
        
        # GRPO Trainer
        elif self.train_weaver_method == 'grpo':
            self.weaver_grpo_training_args.do_eval = False
            self.weaver_grpo_training_args.eval_strategy = 'no'
            self.generation_manager.generation_config.weaver_do_sample = True
            self.generation_manager.generation_config.trigger_do_sample = False
            self.generation_manager.generation_config.temperature = self.weaver_grpo_training_args.temperature
            self.generation_manager.generation_config.max_new_tokens = self.weaver_grpo_training_args.max_completion_length
            
            # self.weaver_train_dataset = self.weaver_train_dataset.select(range(1600))
            
            trainer_cls = WeaverGRPOTrainer
            training_env_cls = self.env_cls
            callbacks = []
            if self.config["dataset"]["name"] == "triviaqa":
                from pathlib import Path
                from memgen.trainer.triviaqa_grpo_runtime import (
                    StrictTriviaQAEnv, TriviaQAGrpoInteraction,
                    TriviaQAWeaverGRPOTrainer, WeaverGradientAudit,
                )
                trainer_cls, training_env_cls = TriviaQAWeaverGRPOTrainer, StrictTriviaQAEnv
                # Prompt-only GRPO leaves inference-latent parameters unused.
                # Non-reentrant checkpointing supports unused-parameter detection;
                # without it DDP fails when the second optimizer step starts.
                if self.weaver_grpo_training_args.ddp_find_unused_parameters is None:
                    self.weaver_grpo_training_args.ddp_find_unused_parameters = True
                self.model.state = self.model.CONVERSATION_STATE
                self.model.config.inference_use_cache = True
                for backbone in (self.model.reasoner, self.model.weaver.model):
                    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                    backbone.config.use_cache = False
                self.generation_manager = TriviaQAGrpoInteraction(
                    self.processing_class, self.model, self.interaction_config
                )
                self.generation_manager.generation_config.weaver_do_sample = True
                self.generation_manager.generation_config.temperature = self.weaver_grpo_training_args.temperature
                self.weaver_grpo_training_args.save_strategy = self.config["run"]["weaver"]["grpo"]["save_strategy"]
                callbacks = [WeaverGradientAudit(Path(self.weaver_grpo_training_args.output_dir))]

            weaver_trainer = trainer_cls(
                model=self.model,
                reward_funcs=[self.env_cls.compute_reward],
                args=self.weaver_grpo_training_args,
                train_dataset=self.weaver_train_dataset,
                eval_dataset=self.weaver_valid_dataset,
                processing_class=self.processing_class,
                # --- add env into trainer ---
                env_class=training_env_cls,
                env_main_config=self.config.get("dataset"),
                generation_manager=self.generation_manager,
                callbacks=callbacks,
            )
        else:
            raise ValueError("Unsupported weaver training method.")

        return weaver_trainer
    
    # ===== train trigger =====
    def _create_trigger_trainer(self):
        
        if self.train_trigger_method == "grpo":
            self.trigger_grpo_training_args.do_eval = False
            self.trigger_grpo_training_args.eval_strategy = 'no'

            if self.env_cls.ENV_CARD == "DYNAMIC":
                from memgen.trainer.multiturn_trigger_runtime import MultiTurnTriggerInteractionManager
                self.generation_manager = MultiTurnTriggerInteractionManager(
                    self.processing_class, self.model, self.interaction_config
                )

            self.generation_manager.generation_config.trigger_do_sample = True
            self.generation_manager.generation_config.weaver_do_sample = False
            self.generation_manager.generation_config.temperature = self.trigger_grpo_training_args.temperature
            self.generation_manager.generation_config.max_new_tokens = self.trigger_grpo_training_args.max_completion_length
            
            trigger_trainer = TriggerGRPOTrainer(
                model=self.model, 
                processing_class=self.processing_class, 
                train_dataset=self.trigger_train_dataset, 
                eval_dataset=self.trigger_valid_dataset, 
                reward_funcs=[self.env_cls.compute_reward],
                args=self.trigger_grpo_training_args,
                generation_config=self.generation_manager.generation_config,
                env_class=self.env_cls,
                env_main_config=self.config.get("dataset"),
                generation_manager=self.generation_manager,
            )
        else:
            raise ValueError("Unsupported trigger training method.")

        return trigger_trainer
    
    # ===== train weaver/trigger =====
    def train(self):

        if self.train_weaver:
            trainer = self._create_weaver_trainer()
            self.model.fix_component('trigger')
            
        if self.train_trigger:
            trainer = self._create_trigger_trainer()
            self.model.fix_component('weaver')

        log_trainable_params(self.model)

        try:
            trainer.train()
            trainer.save_model()
        except RuntimeError as e:
            # Check whether the error is related to running out of memory.
            if "OOM" in str(e) or "out of memory" in str(e).lower():
                logging.error(f"[Runner] Training stopped due to OOM: {e}")
                # Try to save one final checkpoint.
                try:
                    oom_dir = os.path.join(self.working_dir, "model_oom_final")
                    logging.info(f"[Runner] Attempting to save final checkpoint to {oom_dir}")
                    trainer.save_model(oom_dir)
                    logging.info(f"[Runner] Final checkpoint saved successfully")
                except Exception as save_e:
                    logging.error(f"[Runner] Failed to save final checkpoint: {save_e}")
                raise
            else:
                # Re-raise errors unrelated to running out of memory.
                raise
        

    # ===== evaluate =====
    def evaluate(self):
        self.model = self.model.to(torch.bfloat16)

        evaluate_func_mapping = {
            "STATIC": self._static_evaluate,
            "DYNAMIC": self._dynamic_evaluate
        }
        evaluate_func = evaluate_func_mapping.get(self.env.ENV_CARD)
        if evaluate_func is None:
            raise ValueError("The env has unrecogonized ENV_CARD attribute")
        
        return evaluate_func()
    
    def _static_evaluate(self):

        accelerator = Accelerator()

        if accelerator.is_main_process:
            writer = create_tensorboard(save_dir=self.working_dir)
            save_file = os.path.join(self.interaction_config.output_dir, "answer.json")
            recorder = StaticEvalRecorder(
                compute_metrics=[self.env_cls.compute_reward],
                writer=writer,
                log_file=save_file
            )
        else:
            writer = None
            recorder = None

        batch_size = self.interaction_config.batch_size

        test_dataloader = accelerator.prepare(DataLoader(
            dataset=self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=lambda batch: batch
        ))

        model_wrapped = accelerator.prepare_model(model=self.model, evaluation_mode=True)
        model_wrapped.eval()

        for test_batch in tqdm(test_dataloader, disable=not accelerator.is_main_process):
            with unwrap_model_for_generation(model_wrapped, accelerator) as unwrapped_model:
                prompts = [x["prompt"] for x in test_batch]
                prompt_inputs = self.processing_class.apply_chat_template(
                    prompts,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    padding=True,
                    padding_side="left",
                    add_special_tokens=True,
                    return_dict=True
                )
                prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
                gen_batch = InteractionDataProto()
                gen_batch.batch["input_ids"] = prompt_ids.to(accelerator.device)
                gen_batch.batch["attention_mask"] = prompt_mask.to(accelerator.device)
                gen_batch.no_tensor_batch["initial_prompts"] = prompts

                self.generation_manager.actor_rollout_wg = unwrapped_model
                gen_output = self.generation_manager.run_agent_loop(gen_batch)

                completion_ids = gen_output.batch["responses"]
                completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

            # only main rank can write the json
            local_completions = completions
            local_batches = test_batch

            all_completions = gather_objects(local_completions)
            all_batches = gather_objects(local_batches)

            if accelerator.is_main_process:
                for comps, batch in zip(all_completions, all_batches):
                    recorder.record_batch(comps, batch)

        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            recorder.finalize()
            writer.close()

    def _dynamic_evaluate(self):
        
        def _set_batch_envs(batch: list) -> tuple[list[str], list[str], list]:  # batch set envs
            system_prompts, init_user_prompts, envs = [], [], []
            for task_config in batch:
                env = self.env_cls(self.config.get("dataset"))
                system_prompt, init_user_prompt = env.set_env(task_config)

                system_prompts.append(system_prompt)
                init_user_prompts.append(init_user_prompt)
                envs.append(env)
            
            return system_prompts, init_user_prompts, envs
        
        def _build_data_proto(
            system_prompts: list[str], init_user_prompts: list[str], envs: list
        ) -> InteractionDataProto:
            messages = []
            for system_prmopt, init_user_prompt in zip(system_prompts, init_user_prompts):
                system_message = {"role": "system", "content": system_prmopt}
                user_message = {"role": "user", "content": init_user_prompt}
                init_messages = [system_message, user_message]
                messages.append(init_messages)

            data_proto = InteractionDataProto()
            data_proto.no_tensor_batch["init_prompts"] = messages
            data_proto.no_tensor_batch["envs"] = envs

            return data_proto
        
        # ===== body =====
        accelerator = Accelerator()

        if accelerator.is_main_process:
            writer = create_tensorboard(save_dir=self.working_dir) 
            save_file = os.path.join(self.interaction_config.output_dir, "conversations.txt")
            recorder = DynamicEvalRecorder(writer=writer, log_file=save_file)
        else:
            writer = None
            recorder = None

        batch_size = self.interaction_config.batch_size
        
        # prepare dataset and dataloader
        test_dataloader = accelerator.prepare(DataLoader(
            dataset=self.test_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            collate_fn=lambda batch: batch  # use the identity function
        ))

        # prepare model
        model_wrapped = accelerator.prepare_model(model=self.model, evaluation_mode=True)
        model_wrapped.eval()
        
        # batch generate
        for step, test_batch in tqdm(enumerate(test_dataloader), desc="Evaluation"):
            with unwrap_model_for_generation(
                model_wrapped, accelerator
            ) as unwrapped_model:
                system_prompts, init_user_prompts, envs = _set_batch_envs(test_batch) 
                input_data_proto = _build_data_proto(system_prompts, init_user_prompts, envs)
                
                self.generation_manager.actor_rollout_wg = unwrapped_model
                outputs: InteractionDataProto = self.generation_manager.run_agent_loop(input_data_proto)
                
                inter_histories = outputs.no_tensor_batch["inter_histories"]
                inter_context = self.processing_class.apply_chat_template(inter_histories, tokenize=False)

            # calculate batch rewards
            rewards = []
            for env in input_data_proto.no_tensor_batch["envs"]:
                reward = env.feedback()
                rewards.append(reward)
                if hasattr(env, "close"):
                    env.close()

            all_contexts = gather_objects(inter_context)
            all_rewards = gather_objects(rewards)

            if accelerator.is_main_process:
                for conts, rs in zip(all_contexts, all_rewards):
                    recorder.record_batch(conts, rs)
        
        accelerator.wait_for_everyone()

        if accelerator.is_main_process:
            recorder.finalize()
            writer.close()
    
    def _parse_configs(self, configs):
        
        self.train_weaver = configs.get("train_weaver", True)
        self.train_trigger = configs.get("train_trigger", False)
        
        # --- Parse weaver training args ---
        self.train_weaver_method = configs.get("train_weaver_method", "sft")
        if self.train_weaver_method not in ["sft", "grpo"]:
            raise ValueError("Unsupported weaver training method.")
        
        # parse weaver sft training args
        weaver_config = configs.get("weaver", dict())
        weaver_sft_config = weaver_config.get("sft", dict())
        self.weaver_sft_training_args = SFTConfig(**weaver_sft_config)

        # parse weaver grpo training args
        weaver_grpo_config = weaver_config.get("grpo", dict())
        self.weaver_grpo_training_args = GRPOConfig(**weaver_grpo_config)

        # --- Parse trigger training args ---
        trigger_config = configs.get("trigger", dict()) 
        self.train_trigger_method = configs.get("train_trigger_method", "grpo")
        if self.train_trigger_method not in ["grpo"]:
            raise ValueError("Unsupported trigger training method.")
        
        trigger_grpo_config = trigger_config.get("grpo", dict())
        self.trigger_grpo_training_args = GRPOConfig(**trigger_grpo_config)

        # --- update training args ---
        updated_args = {
            "output_dir": os.path.join(self.working_dir, "model"),
            "logging_dir": os.path.join(self.working_dir, "run"),
            "save_strategy": "no"
        }
        for k, v in updated_args.items():
            setattr(self.weaver_sft_training_args, k, v)
            setattr(self.weaver_grpo_training_args, k, v)
            setattr(self.trigger_grpo_training_args, k, v)

        # --- parse interaction args ---
        interaction_configs = configs.get("interaction", {})
        self.interaction_config = InteractionConfig(
            max_turns=interaction_configs.get("max_turns", 30),
            max_start_length=interaction_configs.get("max_start_length", 1024),
            max_prompt_length=interaction_configs.get("max_prompt_length", 4096),
            max_response_length=interaction_configs.get("max_response_length", 512),
            max_obs_length=interaction_configs.get("max_obs_length", 512),
            temperature=interaction_configs.get("temperature", 0.0),
            batch_size=interaction_configs.get("batch_size", 32),
            output_dir=os.path.join(self.working_dir, "evaluate"),
            weaver_do_sample=interaction_configs.get("weaver_do_sample", False),
            trigger_do_sample=interaction_configs.get("trigger_do_sample", False),
        )
