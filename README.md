# MemGen: Weaving Generative Latent Memory for Self-Evolving Agents


## 👋 Introduction
This repo is the official implementation of [**[ICLR 2026] MemGen: Weaving Generative Latent Memory for Self-Evolving Agents**](https://arxiv.org/pdf/2509.24704).

Inspired by the human brain’s ability to dynamically integrate memory and reasoning, MemGen introduces a novel framework that empowers AI agents to evolve through experience—without relying on rigid parameter updates or external databases.

Unlike traditional approaches, MemGen generates latent memory tokens directly within the model’s reasoning stream. It features:
- A Memory Trigger that decides when to recall memory.
- A Memory Weaver that synthesizes past experiences into compact, latent sequences—seamlessly enriching ongoing reasoning.

![alt text](assets/memgen.png)


## ❓ FAQ

Based on helpful discussions and feedback from the community in GitHub Issues (thank you all for the valuable input!), we summarize common reproduction pitfalls and recommended settings below to help you get started smoothly.

#### Q1: Why does the code encounter issues when running on multiple GPUs?

**A:** DDP is supported, but FSDP is not currently supported. Thank you for your understanding.


#### Q2: Where is the multi-turn GRPO code (e.g., for AlfWorld and TriviaQA)?

**A:** Multi-turn Weaver GRPO and Trigger GRPO training and evaluation are supported (see `LOAD_WEAVER_PATH=/path/to/weaver_ckpt bash scripts/train/multiturn_trigger_grpo_triviaqa.sh` and the scripts/checkpoints in the Quick Evaluation table below). Multi-turn environments including TriviaQA, PopQA, ALFWorld, and ScienceWorld are included under `data/` and `configs/latent_memory/`.


#### Q3: What improvements are included in the latest MemGen codebase?

**A:** In the previous version, single-turn training did not use the ChatML template (for both the baseline and MemGen), which led to lower performance. In addition, we identified a small but impactful formatting issue: for the 1.5B model, whether the prompt ends with `\boxed{}` followed by `.` or `\n` significantly affects performance. In particular, appending  `\n` after *“Put your answer within \boxed{}”* can noticeably degrade results compared with appending `.`. While surprising, this behavior was consistent in our tests. The updated codebase consistently applies the ChatML template across all datasets and resolves these formatting inconsistencies. We still observe stable performance gains from MemGen under this unified setup.

We apologize for any inconvenience caused by the earlier version.


#### Q4: Why is training or inference slow?

**A:** We sincerely apologize—the initial release did have several efficiency bottlenecks. Through continuous optimization (including event-batched Weaver SFT via `model.fast_sft`, KV-cache reuse during decoding, batched left-padded evaluation, and `sdpa` / `bf16` with gradient checkpointing), both training and inference speed are now significantly faster (see [#20](https://github.com/bingreeky/MemGen/issues/20) for discussion). Please make sure to pull the latest `main` branch and use the updated scripts.


#### Q5: What about other checkpoints?

**A:** We are genuinely committed to boosting reproducibility—**which is why we continuously release and maintain the full trio of (1) checkpoints, (2) one-click training scripts to reproduce each checkpoint, and (3) one-click evaluation scripts** in the Quick Evaluation table below (we hope those who have tried them have found them reliable). We will continue rolling out further optimizations and updates, and we sincerely apologize for any inconvenience caused along the way!

## 🌎 Setup

Create and activate the MemGen environment:  
Option 1: Install via `requirements.txt`
```
conda create -n memgen python=3.10
conda activate memgen
pip install -r requirements.txt
```

Option 2: Install via `memgen.yml`
```
conda env create -f memgen.yml
conda activate memgen
```

Option 3: Set Up Search Environment  
Please follow the instructions in the [Search-R1](https://github.com/PeterGriffinJin/Search-R1?tab=readme-ov-file#retriever-environment-optional) to configure the retriever environment.

## 🤗 Quick Evaluation

Below are MemGen models across multiple backbones and datasets.

| model | dataset | mode | link | eval_script | train_script |
|-------|---------|------|------|-------------|--------------|
| Qwen2.5-1.5B-Instruct | KodCode | weaver-sft + trigger | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/Qwen2.5-1.5B-Instruct/kodcode/weaver-sft-trigger) | `scripts/eval/qwen2_5_kodcode_sft_trigger.sh` | `scripts/train/qwen2_5_kodcode_sft_trigger.sh` |
| Qwen2.5-1.5B-Instruct | KodCode | weaver-grpo | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/Qwen2.5-1.5B-Instruct/kodcode/weaver-grpo) | `scripts/eval/qwen2_5_kodcode_grpo.sh` | `scripts/train/qwen2_5_kodcode_grpo.sh` |
| Qwen2.5-1.5B-Instruct | GSM8K | weaver-sft + trigger | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/Qwen2.5-1.5B-Instruct/gsm8k/weaver-sft-trigger) | `scripts/eval/qwen2_5_gsm8k_sft_trigger.sh` | `scripts/train/qwen2_5_gsm8k_sft_trigger.sh` |
| Qwen2.5-1.5B-Instruct | GSM8K | weaver-grpo | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/Qwen2.5-1.5B-Instruct/gsm8k/weaver-grpo) | `scripts/eval/qwen2_5_gsm8k_grpo.sh` | `scripts/train/qwen2_5_gsm8k_grpo.sh` |
| Qwen2.5-1.5B-Instruct | TriviaQA | weaver-sft | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/Qwen2.5-1.5B-Instruct/triviaqa/weaver-sft) | `scripts/eval/qwen2_5_triviaqa.sh` | `scripts/train/qwen2_5_triviaqa.sh` |
| SmolLM3-3B | KodCode | weaver-sft | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/SmolLM3-3B/kodcode/weaver-sft) | `scripts/eval/smollm_kodcode.sh` | `scripts/train/smollm_kodcode.sh` |
| SmolLM3-3B | GSM8K | weaver-sft + trigger | [huggingface link](https://huggingface.co/Kana-s/MemGen/tree/main/SmolLM3-3B/gsm8k/weaver-sft-trigger) | `scripts/eval/smollm_gsm8k_sft_trigger.sh` | `scripts/train/smollm_gsm8k_sft_trigger.sh` |
| SmolLM3-3B (Weaver: Qwen2.5-1.5B-Instruct) | TriviaQA | weaver-sft | [huggingface link](https://huggingface.co/KANABOON1/MemGen/tree/main/SmolLM3-3B/triviaqa/weaver-qwen2.5-1.5b/weaver-sft) | `scripts/eval/smollm_triviaqa_qwen_weaver_sft.sh` | `scripts/train/smollm_triviaqa_qwen_weaver_sft.sh` |
| SmolLM3-3B (Weaver: Qwen2.5-1.5B-Instruct) | TriviaQA | weaver-grpo | [huggingface link](https://huggingface.co/KANABOON1/MemGen/tree/main/SmolLM3-3B/triviaqa/weaver-qwen2.5-1.5b/weaver-grpo) | `scripts/eval/smollm_triviaqa_qwen_weaver_grpo.sh` | `scripts/train/smollm_triviaqa_qwen_weaver_grpo.sh` |
| SmolLM3-3B (Weaver: SmolLM3-3B) | TriviaQA | weaver-sft | [huggingface link](https://huggingface.co/KANABOON1/MemGen/tree/main/SmolLM3-3B/triviaqa/weaver-smollm3-3b/weaver-sft) | `scripts/eval/smollm_triviaqa_smollm_weaver_sft.sh` | `scripts/train/smollm_triviaqa_smollm_weaver_sft.sh` |
| SmolLM3-3B (Weaver: SmolLM3-3B) | TriviaQA | weaver-grpo | [huggingface link](https://huggingface.co/KANABOON1/MemGen/tree/main/SmolLM3-3B/triviaqa/weaver-smollm3-3b/weaver-grpo) | `scripts/eval/smollm_triviaqa_smollm_weaver_grpo.sh` | `scripts/train/smollm_triviaqa_smollm_weaver_grpo.sh` |
| Qwen3-8B | GPQA | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen3_8b_gpqa) | `scripts/eval/qwen3_8b_gpqa_eval.sh` | `scripts/train/qwen3_8b_gpqa_weaver_sft.sh` |
| Qwen3-8B | KodCode | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen3_8b_kodcode) | `scripts/eval/qwen3_8b_kodcode_eval.sh` | `scripts/train/qwen3_8b_kodcode_weaver_sft.sh` |
| Qwen3-8B | GSM8K | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen3_8b_gsm8k) | `scripts/eval/qwen3_8b_gsm8k_eval.sh` | `scripts/train/qwen3_8b_gsm8k_weaver_sft.sh` |
| Qwen3-8B | TriviaQA | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen3_8b_triviaqa) | `scripts/eval/qwen3_8b_triviaqa_eval.sh` | `scripts/train/qwen3_8b_triviaqa_weaver_sft.sh` |
| Qwen3-8B | TriviaQA | weaver-grpo | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen3_8b_triviaqa_grpo) | `scripts/eval/qwen3_8b_triviaqa_grpo_eval.sh` | `scripts/train/qwen3_8b_triviaqa_weaver_sft.sh` |
| Qwen2.5-1.5B-Instruct | ALFWorld | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen25_15b_alfworld) | `scripts/eval/qwen25_15b_alfworld_eval.sh` | `scripts/train/qwen25_15b_alfworld_weaver_sft.sh` |
| SmolLM3-3B | ALFWorld | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/smollm3_3b_alfworld) | `scripts/eval/smollm3_3b_alfworld_eval.sh` | `scripts/train/smollm3_3b_alfworld_weaver_sft.sh` |
| Qwen2.5-1.5B-Instruct | ScienceWorld | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/qwen25_15b_sciworld) | `scripts/eval/qwen25_15b_sciworld_eval.sh` | `scripts/train/qwen25_15b_sciworld_weaver_sft.sh` |
| SmolLM3-3B | ScienceWorld | weaver-sft | [huggingface link](https://huggingface.co/greeky/ckpt_resume_p_n/tree/main/ckpts/smollm3_3b_sciworld) | `scripts/eval/smollm3_3b_sciworld_eval.sh` | `scripts/train/smollm3_3b_sciworld_weaver_sft.sh` |


If you prefer to evaluate the vanilla model instead of MemGen, simply modify `memgen/model/modeling_memgen.py` by replacing the active `generate` function with the commented-out alternative `generate` implementation directly above it, and then run the standard evaluation script.


## ▶️ How to Run
MemGen consists of **two modules**: *Weaver* and *Trigger*. We follow a two-stage training approach, training each module separately.

If you would like to reproduce results for a specific dataset + model, please refer to the table above.

### Weaver Model
- **Train the Weaver model** (SFT or GRPO)
    ```bash
    bash scripts/weaver_sft.sh
    bash scripts/weaver_grpo.sh
    ```

- **Evaluate the Weaver model**  
    Before running, make sure to update `LOAD_MODEL_PATH` in `scripts/eval.sh` to point to the trained checkpoint: `<weaver_dir>`
    ```bash
    bash scripts/eval.sh
    ```

### Trigger Model
- **Train the Trigger model**
    ```bash
    bash scripts/trigger_train.sh
    ```
- **Evaluate the Trigger model**  
    Before running, make sure to update `LOAD_MODEL_PATH` in `scripts/eval.sh` to point to the trained checkpoint: `<trigger_dir>`
    ```bash
    bash scripts/eval.sh
    ```

### Options
Set in `configs/latent_memory/<dataset>.yaml` or override with `--options` (e.g. `model.fast_sft True`):
- `model.attn_implementation`: `flash_attention_2` (default), `sdpa` or `eager`.
- `model.fast_sft`: batch Weaver SFT examples instead of processing them one by one (about 2x faster; same loss and gradients up to floating-point summation order). Off by default.




## 🫡 Citation
If you find this repository helpful, a citation to our paper would be greatly appreciated:
```
@article{zhang2025memgen,
  title={MemGen: Weaving Generative Latent Memory for Self-Evolving Agents},
  author={Zhang, Guibin and Fu, Muxin and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2509.24704},
  year={2025}
}
```

## 🙏 Acknowledgement
- We sincerely thank [Search-R1](https://github.com/PeterGriffinJin/Search-R1) for open-sourcing their search web environment.
- We sincerely thank the previous latent reasoning works such as [LatentSeek](https://arxiv.org/abs/2505.13308), [SoftCoT](https://arxiv.org/abs/2502.12134), [R3Mem](https://arxiv.org/abs/2502.15957v1) and so on.
- We also extend our heartfelt thanks to [LAVIS](https://github.com/salesforce/LAVIS) for their code framework design.
