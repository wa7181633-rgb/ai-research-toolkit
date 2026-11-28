# AI Research & Engineering Toolkit (`ai-research-toolkit`)

**Status:** Completed & Production Ready — Available for Sale (`v1.0.0`)

A modular Python toolkit for supervised fine-tuning (SFT), Group Relative Policy Optimization (GRPO) reinforcement learning, synthetic reasoning dataset generation, vLLM inference serving/benchmarking, GSM8K evaluation, and Transformer Lens mechanistic interpretability.

---

## Core Modules

| Module | Path | Key Components | Purpose |
| :--- | :--- | :--- | :--- |
| **CLI Entrypoint** | `toolkit_cli.py` | `status`, `data`, `sft`, `grpo`, `eval`, `serve`, `probe` | Unified command-line interface & readiness check |
| **Training** | `training/` | `train.py`, `grpo_math_train.py`, `rewards.py`, `grpo/`, `lora-dora/`, `unsloth/` | SFT and GRPO RL pipelines with numeric & XML format rewards |
| **Data Pipeline** | `pipeline/` | `synthetic_data.py` | Synthetic reasoning & AST-validated data generation |
| **Evaluation** | `evaluation/` | `eval_gsm8k.py` | Numeric accuracy scoring, XML compliance metrics, and JSON/Markdown reports |
| **Inference** | `inference/` | `vllm_server.py`, `vllm/`, `flashattention/`, `quantization/` | vLLM OpenAI-compatible server, throughput/latency benchmarking, quantization & attention guides |
| **Interpretability** | `interpretability/` | `residual_probe.py`, `transformer_lens_starter.py` | Residual stream layer-by-layer logit attribution probing |
| **Research Prompts** | `prompts/` | `research_ideation.md`, `experiment_design.md`, `reward_modeling.md`, `paper_writing.md` | Structured research & experiment templates |
| **Documentation** | `docs/` | `getting-started.md` | Quickstart setup and workflow guide |
| **Commercial License** | `COMMERCIAL_LICENSE.md` | Single, Commercial & Custom tiers | Sale terms, deliverables & contact details |

---

## Quick Start

```bash
git clone [https://github.com/wa7181633-rgb/ai-research-toolkit.git](https://github.com/wa7181633-rgb/ai-research-toolkit.git)
cd ai-research-toolkit
pip install -r requirements.txt
python toolkit_cli.py status
