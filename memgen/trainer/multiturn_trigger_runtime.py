"""Multi-turn interaction runtime for Trigger-GRPO on DynamicEnv tasks.

Captures exact per-token trigger augmentation decisions across turns without
re-tokenization drift, assigns -100 to template wrapper, observation, and
padding positions, and keeps completion_attention_mask = 1 on all real tokens
(including observations) while skipping already-finished rows on later turns.
"""
from typing import Dict, List, Tuple

import torch

from interactions.base_interaction import InteractionConfig, InteractionDataProto
from interactions.multiturn_interaction import MultiTurnInteractionManager

INVALID_AUGMENTATION_ID = -100


class MultiTurnTriggerInteractionManager(MultiTurnInteractionManager):
    """Multi-turn rollout manager that preserves exact token-to-augmentation_mask alignment."""

    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: InteractionConfig,
        is_validation: bool = False,
    ):
        super().__init__(tokenizer, actor_rollout_wg, config, is_validation)
        self._template_cache = None

    def _get_template_tokens(self) -> Tuple[List[int], List[int], List[int]]:
        """Derive template wrapper token IDs directly from tokenizer.apply_chat_template.

        Returns:
            asst_prefix_ids: tokens opening an assistant turn (e.g. `<|im_start|>assistant\\n`)
            asst_close_ids: tokens closing an assistant turn (e.g. `<|im_end|>\\n`)
            obs_anchor_ids: prefix tokens before an appended user turn, used to extract exact
                user-turn token deltas without duplicating BOS tokens.
        """
        if self._template_cache is not None:
            return self._template_cache

        u_msg = [{"role": "user", "content": "x"}]
        u_only = list(self.tokenizer.apply_chat_template(u_msg, tokenize=True, add_generation_prompt=False))
        u_gen = list(self.tokenizer.apply_chat_template(u_msg, tokenize=True, add_generation_prompt=True))
        if u_gen[: len(u_only)] != u_only:
            raise RuntimeError("Chat template is not prefix-stable for add_generation_prompt.")
        asst_prefix_ids = u_gen[len(u_only) :]

        u_empty_a = list(
            self.tokenizer.apply_chat_template(
                u_msg + [{"role": "assistant", "content": ""}],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if u_empty_a[: len(u_gen)] == u_gen:
            asst_close_ids = u_empty_a[len(u_gen) :]
        else:
            eos_id = self.tokenizer.eos_token_id
            asst_close_ids = [eos_id] if eos_id is not None else []

        self._template_cache = (asst_prefix_ids, asst_close_ids, u_empty_a)
        return self._template_cache

    def _format_user_turn_ids(self, observation: str) -> List[int]:
        """Tokenize an appended user observation turn without BOS duplication."""
        _, _, anchor_ids = self._get_template_tokens()
        full_ids = list(
            self.tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": "x"},
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": observation},
                ],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if full_ids[: len(anchor_ids)] == anchor_ids:
            return full_ids[len(anchor_ids) :]
        return list(
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": observation}],
                tokenize=True,
                add_generation_prompt=False,
            )
        )

    def _left_pad_batch(self, sequences: List[List[int]]) -> Tuple[torch.LongTensor, torch.LongTensor]:
        """Left-pad a list of variable-length token ID lists into (input_ids, attention_mask)."""
        batch_size = len(sequences)
        max_len = max(len(seq) for seq in sequences)
        pad_id = self.tokenizer.pad_token_id
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        for i, seq in enumerate(sequences):
            if seq:
                input_ids[i, -len(seq) :] = torch.tensor(seq, dtype=torch.long)
                attention_mask[i, -len(seq) :] = 1
        return input_ids, attention_mask

    def _trim_generated_turn(
        self, resp_row: torch.Tensor, aug_row: torch.Tensor
    ) -> Tuple[List[int], List[int], bool]:
        """Slice a single row's generated tokens and augmentation mask up to the first EOS (inclusive)."""
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id

        if eos_id is not None:
            eos_positions = (resp_row == eos_id).nonzero(as_tuple=True)[0]
        else:
            eos_positions = torch.empty(0, dtype=torch.long)

        if eos_positions.numel() > 0:
            end_idx = int(eos_positions[0].item()) + 1
            ended_with_eos = True
        else:
            end_idx = resp_row.size(0)
            ended_with_eos = False
            if pad_id is not None and pad_id != eos_id:
                while end_idx > 0 and int(resp_row[end_idx - 1].item()) == pad_id:
                    end_idx -= 1

        return resp_row[:end_idx].tolist(), aug_row[:end_idx].tolist(), ended_with_eos

    def run_agent_loop(self, gen_batch: InteractionDataProto) -> InteractionDataProto:
        """Run multi-turn rollout capturing aligned token IDs, attention masks, and trigger decisions."""
        assert "init_prompts" in gen_batch.no_tensor_batch
        assert "envs" in gen_batch.no_tensor_batch

        init_prompts: List[List[Dict]] = gen_batch.no_tensor_batch["init_prompts"]
        envs: List = gen_batch.no_tensor_batch["envs"]
        batch_size = len(init_prompts)

        asst_prefix_ids, asst_close_ids, _ = self._get_template_tokens()
        eos_id = self.tokenizer.eos_token_id
        max_prompt_length = self.config.max_prompt_length

        init_prompt_token_lists: List[List[int]] = [
            list(self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
            for msgs in init_prompts
        ]
        completion_token_lists: List[List[int]] = [[] for _ in range(batch_size)]
        aug_mask_lists: List[List[int]] = [[] for _ in range(batch_size)]
        assistant_mask_lists: List[List[int]] = [[] for _ in range(batch_size)]
        inter_histories: List[List[Dict]] = [[] for _ in range(batch_size)]

        active_mask = [True] * batch_size
        dones = [False] * batch_size

        for _step in range(self.config.max_turns):
            active_indices: List[int] = []
            prefix_lists: List[List[int]] = []
            for b in range(batch_size):
                if not active_mask[b]:
                    continue
                prefix = init_prompt_token_lists[b] + completion_token_lists[b] + asst_prefix_ids
                if max_prompt_length is not None and len(prefix) >= max_prompt_length:
                    # Stop expanding this trajectory before exceeding context budget so
                    # rollout prefixes stay strictly aligned with training forward pass.
                    active_mask[b] = False
                    continue
                active_indices.append(b)
                prefix_lists.append(prefix)

            if not active_indices:
                break

            batch_input_ids, batch_attention_mask = self._left_pad_batch(prefix_lists)
            prompt_len = batch_input_ids.size(1)

            gen_ids, gen_aug_mask = self.actor_rollout_wg.generate(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                generation_config=self.generation_config,
                return_augmentation_mask=True,
            )
            gen_ids = gen_ids.to("cpu")
            gen_aug_mask = gen_aug_mask.to("cpu")

            raw_responses = gen_ids[:, prompt_len:]
            assert raw_responses.shape == gen_aug_mask.shape, (
                f"Mismatched generated response shape {raw_responses.shape} and "
                f"augmentation mask shape {gen_aug_mask.shape}"
            )

            # Collect active environment steps and observations
            turn_records = []
            raw_observations = []
            for local_idx, b in enumerate(active_indices):
                turn_resp_ids, turn_aug_mask, ended_with_eos = self._trim_generated_turn(
                    raw_responses[local_idx], gen_aug_mask[local_idx]
                )
                raw_resp_str = self.tokenizer.decode(turn_resp_ids, skip_special_tokens=True)
                action_str = envs[b].preprocess_action(raw_resp_str)
                obs, _, done = envs[b].step(action_str)
                turn_records.append((b, turn_resp_ids, turn_aug_mask, ended_with_eos, action_str, bool(done)))
                raw_observations.append(obs if obs is not None else "")

            processed_observations = self._postprocess_observations(raw_observations)

            for (b, turn_resp_ids, turn_aug_mask, ended_with_eos, action_str, done), processed_obs in zip(
                turn_records, processed_observations
            ):
                # 1. Assistant generation prompt wrapper tokens (augmentation_mask = -100)
                completion_token_lists[b].extend(asst_prefix_ids)
                aug_mask_lists[b].extend([INVALID_AUGMENTATION_ID] * len(asst_prefix_ids))
                assistant_mask_lists[b].extend([0] * len(asst_prefix_ids))

                # 2. Exact generated assistant tokens and aligned trigger decisions
                completion_token_lists[b].extend(turn_resp_ids)
                aug_mask_lists[b].extend(turn_aug_mask)
                assistant_mask_lists[b].extend([1] * len(turn_resp_ids))

                # 3. Assistant turn closing tokens (avoid duplicating EOS if already emitted)
                if ended_with_eos and asst_close_ids and asst_close_ids[0] == eos_id:
                    asst_suffix_ids = asst_close_ids[1:]
                else:
                    asst_suffix_ids = asst_close_ids
                if asst_suffix_ids:
                    completion_token_lists[b].extend(asst_suffix_ids)
                    aug_mask_lists[b].extend([INVALID_AUGMENTATION_ID] * len(asst_suffix_ids))
                    assistant_mask_lists[b].extend([0] * len(asst_suffix_ids))

                # 4. Human-readable history (skip empty observations)
                inter_histories[b].append({"role": "assistant", "content": action_str})
                if processed_obs:
                    inter_histories[b].append({"role": "user", "content": processed_obs})

                # 5. Append observation tokens only if episode continues
                if done:
                    dones[b] = True
                    active_mask[b] = False
                else:
                    obs_ids = self._format_user_turn_ids(processed_obs)
                    completion_token_lists[b].extend(obs_ids)
                    aug_mask_lists[b].extend([INVALID_AUGMENTATION_ID] * len(obs_ids))
                    assistant_mask_lists[b].extend([0] * len(obs_ids))

        return self._pack_outputs(
            init_prompts=init_prompts,
            inter_histories=inter_histories,
            init_prompt_token_lists=init_prompt_token_lists,
            completion_token_lists=completion_token_lists,
            aug_mask_lists=aug_mask_lists,
            assistant_mask_lists=assistant_mask_lists,
            dones=dones,
        )

    def _pack_outputs(
        self,
        init_prompts: List[List[Dict]],
        inter_histories: List[List[Dict]],
        init_prompt_token_lists: List[List[int]],
        completion_token_lists: List[List[int]],
        aug_mask_lists: List[List[int]],
        assistant_mask_lists: List[List[int]],
        dones: List[bool],
    ) -> InteractionDataProto:
        batch_size = len(init_prompt_token_lists)
        pad_id = self.tokenizer.pad_token_id

        # Left-pad prompt_ids / prompt_mask
        prompt_ids, prompt_mask = self._left_pad_batch(init_prompt_token_lists)

        # Right-pad completion_ids / completion_attention_mask / assistant_mask / augmentation_mask
        max_comp_len = max((len(seq) for seq in completion_token_lists), default=1)
        max_comp_len = max(max_comp_len, 1)

        completion_ids = torch.full((batch_size, max_comp_len), pad_id, dtype=torch.long)
        completion_attention_mask = torch.zeros((batch_size, max_comp_len), dtype=torch.long)
        assistant_mask = torch.zeros((batch_size, max_comp_len), dtype=torch.long)
        augmentation_mask = torch.full(
            (batch_size, max_comp_len), INVALID_AUGMENTATION_ID, dtype=torch.long
        )

        for b in range(batch_size):
            comp = completion_token_lists[b]
            aug = aug_mask_lists[b]
            asst = assistant_mask_lists[b]
            assert len(comp) == len(aug) == len(asst)
            if comp:
                n = len(comp)
                completion_ids[b, :n] = torch.tensor(comp, dtype=torch.long)
                completion_attention_mask[b, :n] = 1
                assistant_mask[b, :n] = torch.tensor(asst, dtype=torch.long)
                augmentation_mask[b, :n] = torch.tensor(aug, dtype=torch.long)

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_attention_mask], dim=1)
        info_mask = torch.cat([torch.zeros_like(prompt_mask), assistant_mask], dim=1)

        output = InteractionDataProto()
        output.batch["prompts"] = prompt_ids
        output.batch["prompt_mask"] = prompt_mask
        output.batch["responses"] = completion_ids
        output.batch["completion_attention_mask"] = completion_attention_mask
        output.batch["completion_mask"] = assistant_mask
        output.batch["augmentation_mask"] = augmentation_mask
        output.batch["input_ids"] = input_ids
        output.batch["attention_mask"] = attention_mask
        output.batch["info_mask"] = info_mask
        output.no_tensor_batch["inter_histories"] = [
            prompt + inter for prompt, inter in zip(init_prompts, inter_histories)
        ]
        output.no_tensor_batch["dones"] = dones
        return output
