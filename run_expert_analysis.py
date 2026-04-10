"""
DeepSeek-MoE Expert Load Analysis Tool

This script:
1. Loads the DeepSeek-MoE 16B model
2. Hooks into the MoE gating mechanism to monitor expert routing
3. Runs different task types (code, math, translation, QA, summarization, reasoning)
4. Records and visualizes expert activation patterns per task type
5. Computes per-layer Coefficient of Variation (CV) to measure load balance
6. Generates heatmaps, CV plots, and detailed CSV/text reports

Usage:
    # Use builtin hand-written prompts (default, 5 prompts per task)
    python run_expert_analysis.py --task all
    python run_expert_analysis.py --task code

    # Use standard benchmark datasets (local JSON files in datasets/ directory)
    python run_expert_analysis.py --dataset standard --task all
    python run_expert_analysis.py --dataset standard --task code --num_samples 10

Dataset Configuration:
    Two prompt sources are supported via the --dataset flag:

    1. builtin (default): Hand-written prompts defined in TASK_PROMPTS dict.
       Each task has 5 representative prompts.

    2. standard: Prompts from well-known benchmark datasets.
       Data is loaded from local JSON files in the datasets/ directory.
       If a local file is not found, it falls back to downloading from
       HuggingFace (requires network access and the 'datasets' library).

       Supported tasks and their standard datasets:
         - code:          HumanEval      (datasets/code.json)
         - math:          GSM8K          (datasets/math.json)
         - reasoning:     ARC-Challenge  (datasets/reasoning.json)
         - qa:            TriviaQA       (datasets/qa.json)
         - translation:   FLORES en→zh   (datasets/translation.json)
         - summarization: XSum           (datasets/summarization.json)

       Each JSON file contains a list of {"source": "...", "prompt": "..."} objects.
       To add custom datasets, simply create a new JSON file in datasets/ with the
       same format, and add a corresponding entry in STANDARD_DATASETS dict.

    Key arguments:
       --dataset {builtin,standard}  Prompt source (default: builtin)
       --num_samples N               Samples per task for standard datasets (default: 20)
       --task {all,code,math,translation,qa,summarization,reasoning}
       --max_new_tokens N            Max tokens to generate per prompt (default: 128)
       --output_dir DIR              Output directory for results (default: expert_analysis_results)
       --offload                     Enable CPU offload for GPUs with < 40GB VRAM
"""

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig


# ============================================================
# 1. Task Definitions - Different task types for expert analysis
# ============================================================

TASK_PROMPTS = {
    "code": [
        "Write a Python function to implement binary search on a sorted array.",
        "Implement a linked list class in Python with insert, delete, and search methods.",
        "Write a Python function to find the longest common subsequence of two strings.",
        "Implement a depth-first search algorithm for a graph in Python.",
        "Write a Python decorator that caches function results with a TTL expiration.",
    ],
    "math": [
        "Solve the equation: 3x^2 - 12x + 9 = 0. Show all steps.",
        "Calculate the integral of sin(x) * cos(x) dx from 0 to pi/2.",
        "Prove that the sum of first n natural numbers is n(n+1)/2.",
        "Find the eigenvalues of the matrix [[4, 1], [2, 3]].",
        "A ball is thrown upward with initial velocity 20 m/s. Calculate the maximum height reached.",
    ],
    "translation": [
        "Translate the following English text to Chinese: 'The rapid development of artificial intelligence is transforming industries worldwide.'",
        "Translate the following Chinese text to English: '深度学习模型在自然语言处理任务中取得了显著的进展。'",
        "Translate the following English text to Chinese: 'Mixture of Experts models achieve high performance with reduced computational cost.'",
        "Translate the following Chinese text to English: '专家混合模型通过路由机制将不同的输入分配给不同的专家网络。'",
        "Translate the following English text to Chinese: 'Climate change poses significant challenges to global food security and biodiversity.'",
    ],
    "qa": [
        "What is the difference between TCP and UDP protocols? Explain their use cases.",
        "Explain how transformers work in natural language processing.",
        "What are the main differences between supervised and unsupervised learning?",
        "Describe the key principles of object-oriented programming.",
        "What is the CAP theorem in distributed systems?",
    ],
    "summarization": [
        "Summarize the key concepts: Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on the development of computer programs that can access data and use it to learn for themselves. The process begins with observations or data, such as examples, direct experience, or instruction, to look for patterns in data and make better decisions in the future.",
        "Summarize: The Internet of Things (IoT) refers to the network of physical objects embedded with sensors, software, and other technologies for the purpose of connecting and exchanging data with other devices and systems over the internet. These devices range from ordinary household objects to sophisticated industrial tools. With more than 7 billion connected IoT devices today, experts are expecting this number to grow to 10 billion by 2020 and 22 billion by 2025.",
        "Summarize the following: Quantum computing is a type of computation that harnesses quantum mechanical phenomena such as superposition and entanglement to process information. Unlike classical computers that use bits as the smallest unit of data, quantum computers use quantum bits or qubits. A qubit can exist in multiple states simultaneously, which allows quantum computers to solve certain problems exponentially faster than classical computers.",
        "Summarize: Blockchain is a distributed ledger technology that maintains a continuously growing list of records called blocks that are linked and secured using cryptography. Each block contains a cryptographic hash of the previous block, a timestamp, and transaction data. By design, a blockchain is resistant to modification of the data. It is an open, distributed ledger that can record transactions between two parties efficiently and in a verifiable and permanent way.",
        "Summarize: Neural networks are computing systems inspired by biological neural networks that constitute animal brains. They are based on a collection of connected units called artificial neurons, which loosely model the neurons in a biological brain. Each connection can transmit a signal from one neuron to another. The receiving neuron processes the signal and can signal downstream neurons connected to it.",
    ],
    "reasoning": [
        "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Explain your reasoning.",
        "A farmer has 17 sheep. All but 9 die. How many sheep are left? Explain step by step.",
        "Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. Each label is wrong. You can pick one fruit from one box. How do you determine the correct labels?",
        "If it takes 5 machines 5 minutes to make 5 widgets, how long would it take 100 machines to make 100 widgets?",
        "You have 8 identical-looking balls. One is heavier. Using a balance scale, what is the minimum number of weighings needed to find it?",
    ],
}


# ============================================================
# 1b. Standard Dataset Configuration
# ============================================================

STANDARD_DATASETS = {
    "code": {
        "dataset": "openai/openai_humaneval",
        "split": "test",
        "prompt_fn": lambda row: row["prompt"],  # function signature + docstring
        "description": "HumanEval - 164 Python coding tasks",
    },
    "math": {
        "dataset": "openai/gsm8k",
        "subset": "main",
        "split": "test",
        "prompt_fn": lambda row: row["question"],
        "description": "GSM8K - grade school math word problems",
    },
    "reasoning": {
        "dataset": "allenai/ai2_arc",
        "subset": "ARC-Challenge",
        "split": "test",
        "prompt_fn": lambda row: (
            row["question"] + "\nChoices: " +
            ", ".join(f"({l}) {t}" for l, t in
                      zip(row["choices"]["label"], row["choices"]["text"]))
        ),
        "description": "ARC-Challenge - science reasoning multiple choice",
    },
    "qa": {
        "dataset": "mandarjoshi/trivia_qa",
        "subset": "rc.nocontext",
        "split": "validation",
        "prompt_fn": lambda row: row["question"],
        "description": "TriviaQA - open-domain QA",
    },
    "translation": {
        "dataset": "facebook/flores",
        "subset": "eng_Latn-zho_Hans",
        "split": "devtest",
        "prompt_fn": lambda row: (
            f"Translate the following English text to Chinese: '{row['sentence_eng_Latn']}'"
        ),
        "description": "FLORES - English to Chinese translation",
    },
    "summarization": {
        "dataset": "EdinburghNLP/xsum",
        "split": "test",
        "prompt_fn": lambda row: f"Summarize the following article:\n{row['document']}",
        "description": "XSum - extreme summarization",
    },
}


LOCAL_DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")


def load_standard_prompts(task: str, num_samples: int = 20, seed: int = 42) -> List[str]:
    """
    Load prompts for a given task. Tries local JSON files first, then
    falls back to downloading from HuggingFace.

    Local files are stored in datasets/{task}.json, each containing a list
    of objects with a "prompt" field.

    Args:
        task: Task name (must be a key in STANDARD_DATASETS)
        num_samples: Number of samples to draw
        seed: Random seed for reproducible sampling

    Returns:
        List of prompt strings
    """
    import random

    if task not in STANDARD_DATASETS:
        raise ValueError(f"No standard dataset configured for task '{task}'. "
                         f"Available: {list(STANDARD_DATASETS.keys())}")

    cfg = STANDARD_DATASETS[task]

    # --- Try local JSON first ---
    local_path = os.path.join(LOCAL_DATASET_DIR, f"{task}.json")
    if os.path.exists(local_path):
        print(f"  [Dataset] Loading from local file: {local_path}")
        with open(local_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        all_prompts = [item["prompt"] for item in data if item.get("prompt")]

        rng = random.Random(seed)
        if len(all_prompts) > num_samples:
            all_prompts = rng.sample(all_prompts, num_samples)
        print(f"  [Dataset] Loaded {len(all_prompts)} prompts for '{task}' "
              f"(source: {cfg['description']})")
        return all_prompts

    # --- Fallback: download from HuggingFace ---
    print(f"  [Dataset] Local file not found: {local_path}")
    print(f"  [Dataset] Downloading from HuggingFace: {cfg['dataset']}...")
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install the 'datasets' library: "
                          "pip install datasets -i https://mirrors.aliyun.com/pypi/simple/")

    load_args = [cfg["dataset"]]
    if cfg.get("subset"):
        load_args.append(cfg["subset"])

    ds = load_dataset(*load_args, split=cfg["split"])

    if len(ds) > num_samples:
        ds = ds.shuffle(seed=seed).select(range(num_samples))
    elif len(ds) < num_samples:
        print(f"  [Dataset] Warning: only {len(ds)} samples available (requested {num_samples})")

    prompts = []
    for row in ds:
        try:
            prompt = cfg["prompt_fn"](row)
            if prompt and len(prompt.strip()) > 0:
                prompts.append(prompt.strip())
        except Exception as e:
            print(f"  [Dataset] Skipped a row: {e}")

    print(f"  [Dataset] Loaded {len(prompts)} prompts for '{task}'")

    # Cache locally for next time
    os.makedirs(LOCAL_DATASET_DIR, exist_ok=True)
    cache_data = [{"source": cfg["dataset"], "prompt": p} for p in prompts]
    with open(local_path, "w", encoding="utf-8") as f:
        json.dump(cache_data, f, ensure_ascii=False, indent=2)
    print(f"  [Dataset] Cached to: {local_path}")

    return prompts


def get_prompts_for_task(task: str, use_standard: bool = False,
                         num_samples: int = 20) -> List[str]:
    """
    Get prompts for a task, either from builtin TASK_PROMPTS or standard datasets.

    Args:
        task: Task name
        use_standard: If True, load from HuggingFace standard datasets
        num_samples: Number of samples when using standard datasets

    Returns:
        List of prompt strings
    """
    if use_standard:
        return load_standard_prompts(task, num_samples=num_samples)
    else:
        if task not in TASK_PROMPTS:
            raise ValueError(f"Unknown task '{task}'. Available: {list(TASK_PROMPTS.keys())}")
        return TASK_PROMPTS[task]


# ============================================================
# 2. Expert Load Monitor - Hooks into MoE gating layers
# ============================================================

class ExpertLoadMonitor:
    """
    Monitors expert activation patterns in the DeepSeek-MoE model.

    Hooks into the gating mechanism of each MoE layer to record:
    - Which experts are selected for each token
    - The routing weights assigned to each expert
    - Expert activation frequency (load)
    """

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.expert_records = defaultdict(list)
        # Records: {layer_idx: [{expert_ids: [...], routing_weights: [...], ...}, ...]}
        self.current_task = None
        self._install_hooks()

    def _find_moe_layers(self):
        """
        Find all MoE gating layers in the model.
        DeepSeek-MoE uses a gating network in each MoE layer.
        The gate module computes routing weights for experts.
        """
        moe_gates = []
        for name, module in self.model.named_modules():
            # DeepSeek-MoE gate module name patterns
            if 'gate' in name.lower() and hasattr(module, 'weight'):
                # Check if this is a MoE gate (not attention gate or other)
                parent_name = '.'.join(name.split('.')[:-1])
                parent = dict(self.model.named_modules()).get(parent_name)
                if parent is not None and hasattr(parent, 'experts'):
                    moe_gates.append((name, module, parent))
        return moe_gates

    def _install_hooks(self):
        """Install forward hooks on all MoE layers to capture routing decisions."""
        # Try to find MoE blocks by looking at the model structure
        moe_layers = []
        for name, module in self.model.named_modules():
            module_type = type(module).__name__
            # DeepSeek-MoE uses MoEGate or similar naming
            if 'MoE' in module_type or 'moe' in name:
                if hasattr(module, 'gate') or hasattr(module, 'experts'):
                    moe_layers.append((name, module))

        if not moe_layers:
            # Fallback: look for the actual gate/router modules
            for name, module in self.model.named_modules():
                module_type = type(module).__name__
                if 'Gate' in module_type or 'Router' in module_type:
                    moe_layers.append((name, module))

        print(f"\n[Monitor] Found {len(moe_layers)} MoE-related modules:")
        for name, module in moe_layers:
            print(f"  - {name} ({type(module).__name__})")

        # Install hooks on MoE layers
        for name, module in moe_layers:
            hook = module.register_forward_hook(
                self._make_hook(name)
            )
            self.hooks.append(hook)

        if not self.hooks:
            print("[Monitor] WARNING: No MoE layers found. Trying to hook all decoder layers...")
            self._install_decoder_hooks()

    def _install_decoder_hooks(self):
        """Fallback: install hooks on decoder layers and inspect MoE routing."""
        for name, module in self.model.named_modules():
            module_type = type(module).__name__
            if 'DecoderLayer' in module_type or 'DeepseekDecoderLayer' in module_type:
                if hasattr(module, 'mlp') and hasattr(module.mlp, 'gate'):
                    hook_name = f"{name}.mlp"
                    hook = module.mlp.register_forward_hook(
                        self._make_hook(hook_name)
                    )
                    self.hooks.append(hook)
                    print(f"  - Hooked: {hook_name} ({type(module.mlp).__name__})")

    def _make_hook(self, layer_name):
        """Create a forward hook for a specific MoE layer."""
        monitor = self

        def hook_fn(module, input, output):
            if not monitor.recording:
                return

            # Try to extract routing info from different possible architectures
            record = {"layer_name": layer_name, "timestamp": time.time()}

            # Method 1: Module stores routing weights directly
            if hasattr(module, 'expert_gate') or hasattr(module, 'gate'):
                gate = getattr(module, 'gate', getattr(module, 'expert_gate', None))
                if gate is not None and hasattr(gate, 'weight'):
                    record["gate_weight_shape"] = list(gate.weight.shape)

            # Method 2: Check if the module output contains routing info
            # DeepSeek-MoE gate typically outputs (topk_idx, topk_weight, aux_loss)
            if isinstance(output, tuple) and len(output) >= 2:
                try:
                    if isinstance(output[0], torch.Tensor):
                        # Could be (hidden_states, ...) or (topk_idx, topk_weight, ...)
                        out_0 = output[0]
                        if out_0.dim() >= 2 and out_0.shape[-1] < 256:
                            # Likely routing indices
                            record["routing_indices"] = out_0.detach().cpu().numpy().tolist()
                        if len(output) > 1 and isinstance(output[1], torch.Tensor):
                            out_1 = output[1]
                            if out_1.shape == out_0.shape:
                                record["routing_weights"] = out_1.detach().cpu().float().numpy().tolist()
                except Exception:
                    pass

            # Method 3: Look for expert selection info stored on the module
            for attr_name in ['topk_idx', 'expert_index', 'selected_experts',
                              'router_logits', 'routing_weights', 'gate_logits']:
                if hasattr(module, attr_name):
                    val = getattr(module, attr_name)
                    if isinstance(val, torch.Tensor):
                        record[attr_name] = val.detach().cpu().float().numpy().tolist()

            monitor.expert_records[monitor.current_task].append(record)

        return hook_fn

    @property
    def recording(self):
        return self.current_task is not None

    def start_recording(self, task_name: str):
        """Start recording expert activations for a task."""
        self.current_task = task_name

    def stop_recording(self):
        """Stop recording."""
        self.current_task = None

    def clear(self):
        """Clear all records."""
        self.expert_records.clear()

    def remove_hooks(self):
        """Remove all installed hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

    def get_summary(self) -> Dict:
        """Get a summary of expert load distribution per task."""
        summary = {}
        for task, records in self.expert_records.items():
            task_summary = {
                "num_records": len(records),
                "layers": defaultdict(lambda: {"activation_count": 0, "routing_info": []}),
            }
            for rec in records:
                layer = rec.get("layer_name", "unknown")
                task_summary["layers"][layer]["activation_count"] += 1
                if "routing_indices" in rec:
                    task_summary["layers"][layer]["routing_info"].append(rec["routing_indices"])
                if "routing_weights" in rec:
                    task_summary["layers"][layer]["routing_info"].append(rec["routing_weights"])
            summary[task] = task_summary
        return summary


# ============================================================
# 3. Enhanced Expert Monitor with Deep Gating Inspection
# ============================================================

class DeepSeekMoEExpertMonitor:
    """
    A more targeted monitor specifically designed for DeepSeek-MoE architecture.

    DeepSeek-MoE uses:
    - Shared experts: always activated
    - Routed experts: selectively activated via top-k gating
    - Fine-grained expert segmentation

    This monitor intercepts the gating computation to capture:
    - Gate logits (pre-softmax scores for each expert)
    - Top-K expert selection indices
    - Top-K routing weights
    """

    def __init__(self, model):
        self.model = model
        self.hooks = []
        self.gate_outputs = defaultdict(list)  # {task: [{layer, logits, topk_idx, topk_weight}, ...]}
        self.current_task = None
        self._recording = False
        self._analyze_model_structure()
        self._install_gate_hooks()

    def _analyze_model_structure(self):
        """Analyze and print the model's MoE structure."""
        print("\n" + "=" * 70)
        print("Model Architecture Analysis")
        print("=" * 70)

        self.num_experts = None
        self.num_shared_experts = None
        self.top_k = None
        self.moe_layer_names = []

        config = self.model.config
        if hasattr(config, 'n_routed_experts'):
            self.num_experts = config.n_routed_experts
            print(f"  Routed Experts: {self.num_experts}")
        if hasattr(config, 'n_shared_experts'):
            self.num_shared_experts = config.n_shared_experts
            print(f"  Shared Experts: {self.num_shared_experts}")
        if hasattr(config, 'num_experts_per_tok'):
            self.top_k = config.num_experts_per_tok
            print(f"  Top-K per token: {self.top_k}")
        if hasattr(config, 'num_hidden_layers'):
            print(f"  Num Hidden Layers: {config.num_hidden_layers}")
        if hasattr(config, 'first_k_dense_replace'):
            print(f"  First K Dense Layers: {config.first_k_dense_replace}")
        if hasattr(config, 'moe_layer_freq'):
            print(f"  MoE Layer Frequency: {config.moe_layer_freq}")

        # Find MoE MLP layers
        for name, module in self.model.named_modules():
            cls_name = type(module).__name__
            if 'MoE' in cls_name:
                self.moe_layer_names.append(name)
                if self.num_experts is None and hasattr(module, 'experts'):
                    self.num_experts = len(module.experts)
                if self.top_k is None and hasattr(module, 'gate'):
                    if hasattr(module.gate, 'top_k'):
                        self.top_k = module.gate.top_k

        print(f"  MoE Layers Found: {len(self.moe_layer_names)}")
        if self.moe_layer_names:
            print(f"  Layer Names: {self.moe_layer_names[:3]}...")
        print("=" * 70 + "\n")

    def _install_gate_hooks(self):
        """Install hooks on gate/router modules within MoE layers."""
        hooked = 0
        for name, module in self.model.named_modules():
            cls_name = type(module).__name__

            # Hook the MoE MLP forward to get gate outputs
            if 'MoE' in cls_name and (hasattr(module, 'gate') or hasattr(module, 'router')):
                gate = getattr(module, 'gate', getattr(module, 'router', None))
                if gate is not None:
                    hook = gate.register_forward_hook(self._make_gate_hook(name))
                    self.hooks.append(hook)
                    hooked += 1

        print(f"[DeepSeekMoEMonitor] Installed {hooked} gate hooks.")

        if hooked == 0:
            # Broader search: any module with 'gate' that looks like a routing gate
            print("[DeepSeekMoEMonitor] Trying broader gate search...")
            for name, module in self.model.named_modules():
                cls_name = type(module).__name__
                if ('Gate' in cls_name or 'gate' in cls_name) and hasattr(module, 'forward'):
                    hook = module.register_forward_hook(self._make_gate_hook(name))
                    self.hooks.append(hook)
                    hooked += 1
            print(f"[DeepSeekMoEMonitor] Installed {hooked} hooks (broad search).")

    def _make_gate_hook(self, layer_name):
        """Create hook for a gate module. Captures logits and top-k selection."""
        monitor = self

        def hook_fn(module, input, output):
            if not monitor._recording:
                return

            record = {"layer": layer_name}

            # The gate forward typically receives hidden_states and outputs routing info
            # Common pattern: output = (topk_idx, topk_weight) or (topk_idx, topk_weight, aux_loss)
            if isinstance(output, tuple):
                for i, o in enumerate(output):
                    if isinstance(o, torch.Tensor):
                        t = o.detach().cpu()
                        if t.dtype in (torch.int32, torch.int64, torch.long):
                            record[f"topk_idx"] = t.numpy()
                        elif t.numel() == 1:
                            record[f"aux_loss"] = t.item()
                        elif t.dim() >= 2:
                            if f"topk_idx" not in record:
                                record[f"gate_scores_{i}"] = t.float().numpy()
                            else:
                                record[f"topk_weight"] = t.float().numpy()
            elif isinstance(output, torch.Tensor):
                record["gate_output"] = output.detach().cpu().float().numpy()

            # Also try to capture the logits from input -> gate weight multiplication
            if hasattr(module, 'weight') and len(input) > 0:
                try:
                    hidden = input[0]
                    if isinstance(hidden, torch.Tensor):
                        # gate_logits = hidden @ gate_weight.T
                        logits = torch.matmul(
                            hidden.detach().float(),
                            module.weight.detach().float().T
                        )
                        record["gate_logits"] = logits.cpu().numpy()
                except Exception:
                    pass

            monitor.gate_outputs[monitor.current_task].append(record)

        return hook_fn

    def start_recording(self, task_name: str):
        self.current_task = task_name
        self._recording = True

    def stop_recording(self):
        self._recording = False
        self.current_task = None

    def clear(self):
        self.gate_outputs.clear()

    def remove_hooks(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    def compute_expert_load(self) -> Dict:
        """
        Compute expert load statistics per task.

        Note: experts are layer-specific — expert_i in layer A is completely
        different from expert_i in layer B.  All statistics are computed
        per-layer first, then optionally averaged across layers.

        Returns dict: {
            task_name: {
                "per_layer": {layer: {expert_id: count, ...}},
                "per_layer_cv": {layer: float},
                "mean_cv": float,          # average CV across layers
                "total_tokens": int,
                "num_records": int,
            }
        }
        """
        results = {}

        for task, records in self.gate_outputs.items():
            per_layer = defaultdict(lambda: defaultdict(int))
            total_tokens = 0

            for rec in records:
                layer = rec.get("layer", "unknown")

                # Extract expert indices from the record
                topk_idx = rec.get("topk_idx", None)
                if topk_idx is not None:
                    if isinstance(topk_idx, np.ndarray):
                        flat_idx = topk_idx.flatten()
                        for eid in flat_idx:
                            per_layer[layer][int(eid)] += 1
                        total_tokens += topk_idx.shape[0] if topk_idx.ndim >= 1 else 1

            # Compute per-layer CV (coefficient of variation)
            per_layer_cv = {}
            for layer, expert_counts in per_layer.items():
                counts = np.array(list(expert_counts.values()))
                if len(counts) > 0 and np.mean(counts) > 0:
                    per_layer_cv[layer] = float(np.std(counts) / np.mean(counts))
                else:
                    per_layer_cv[layer] = 0.0

            mean_cv = float(np.mean(list(per_layer_cv.values()))) if per_layer_cv else 0.0

            results[task] = {
                "per_layer": {k: dict(v) for k, v in per_layer.items()},
                "per_layer_cv": per_layer_cv,
                "mean_cv": mean_cv,
                "total_tokens": total_tokens,
                "num_records": len(records),
            }

        return results


# ============================================================
# 4. Visualization
# ============================================================

def export_text_report(expert_load_data: Dict, output_dir: str):
    """Generate text/CSV reports when matplotlib is not available."""
    import csv
    os.makedirs(output_dir, exist_ok=True)
    tasks = list(expert_load_data.keys())
    if not tasks:
        print("[Report] No data to export.")
        return

    # CSV: per-layer CV summary across tasks
    cv_csv_path = os.path.join(output_dir, "expert_load_cv_per_layer.csv")
    with open(cv_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer"] + [t.upper() for t in tasks])
        all_layers = set()
        for t in tasks:
            all_layers.update(expert_load_data[t].get("per_layer_cv", {}).keys())
        for layer in sorted(all_layers):
            row = [layer]
            for t in tasks:
                cv_val = expert_load_data[t].get("per_layer_cv", {}).get(layer, 0)
                row.append(f"{cv_val:.4f}")
            writer.writerow(row)
    print(f"[Report] Per-layer CV CSV saved: {cv_csv_path}")

    # Text summary
    txt_path = os.path.join(output_dir, "expert_load_summary.txt")
    with open(txt_path, "w") as f:
        for t in tasks:
            data = expert_load_data[t]
            f.write(f"\n{'='*60}\n")
            f.write(f"Task: {t.upper()}\n")
            f.write(f"  Records captured: {data['num_records']}\n")
            f.write(f"  Tokens processed: {data['total_tokens']}\n")
            f.write(f"  Mean CV (across layers): {data['mean_cv']:.4f}\n")
            f.write(f"  Layers with data: {len(data['per_layer'])}\n")

            # Per-layer top/bottom experts
            per_layer = data["per_layer"]
            per_layer_cv = data.get("per_layer_cv", {})
            for layer in sorted(per_layer.keys()):
                expert_counts = per_layer[layer]
                cv = per_layer_cv.get(layer, 0)
                top3 = sorted(expert_counts.items(), key=lambda x: -x[1])[:3]
                bot3 = sorted(expert_counts.items(), key=lambda x: x[1])[:3]
                f.write(f"\n  [{layer}] CV={cv:.4f}\n")
                f.write(f"    Top-3:    {top3}\n")
                f.write(f"    Bottom-3: {bot3}\n")
    print(f"[Report] Summary saved: {txt_path}")

    # Per-layer CSV
    for t in tasks:
        per_layer = expert_load_data[t]["per_layer"]
        if not per_layer:
            continue
        layer_csv = os.path.join(output_dir, f"expert_load_per_layer_{t}.csv")
        layer_experts = set()
        for l in per_layer:
            layer_experts.update(per_layer[l].keys())
        layer_experts = sorted(layer_experts)
        with open(layer_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["layer"] + [f"expert_{eid}" for eid in layer_experts])
            for layer in sorted(per_layer.keys()):
                row = [layer] + [per_layer[layer].get(eid, 0) for eid in layer_experts]
                writer.writerow(row)
        print(f"[Report] Per-layer CSV saved: {layer_csv}")


def visualize_expert_loads(expert_load_data: Dict, output_dir: str):
    """Generate visualizations of expert load distribution."""
    # Always export text/CSV reports first
    export_text_report(expert_load_data, output_dir)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
    except ImportError:
        print("[Visualization] matplotlib not installed. Skipping plots.")
        print("  Install with: pip install matplotlib")
        print("  Text/CSV reports have been saved above.")
        return

    os.makedirs(output_dir, exist_ok=True)

    tasks = list(expert_load_data.keys())
    if not tasks:
        print("[Visualization] No data to visualize.")
        return

    # --- Plot 1: Per-layer CV comparison across tasks ---
    if len(tasks) >= 1:
        fig, ax = plt.subplots(figsize=(14, 6))
        for task in tasks:
            per_layer_cv = expert_load_data[task].get("per_layer_cv", {})
            if per_layer_cv:
                layers_sorted = sorted(per_layer_cv.keys())
                cvs = [per_layer_cv[l] for l in layers_sorted]
                short_names = [l.replace('model.layers.', 'L').replace('.mlp', '') for l in layers_sorted]
                ax.plot(range(len(layers_sorted)), cvs, marker='o', markersize=4, label=task.upper())
        ax.set_xlabel("MoE Layer")
        ax.set_ylabel("Coefficient of Variation (CV)")
        ax.set_title("Per-Layer Expert Load Balance by Task", fontsize=14, fontweight='bold')
        ax.legend()
        if layers_sorted:
            ax.set_xticks(range(len(layers_sorted)))
            ax.set_xticklabels(short_names, rotation=45, fontsize=7)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        path = os.path.join(output_dir, "expert_load_cv_by_layer.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Visualization] Saved: {path}")

    # --- Plot 3: Per-layer expert load for each task ---
    for task in tasks:
        per_layer = expert_load_data[task]["per_layer"]
        if not per_layer:
            continue

        layers = sorted(per_layer.keys())
        if len(layers) == 0:
            continue

        layer_experts = set()
        for l in layers:
            layer_experts.update(per_layer[l].keys())
        layer_experts = sorted(layer_experts)

        if not layer_experts:
            continue

        heatmap = np.zeros((len(layers), len(layer_experts)))
        for i, layer in enumerate(layers):
            for j, eid in enumerate(layer_experts):
                heatmap[i, j] = per_layer[layer].get(eid, 0)

        fig, ax = plt.subplots(figsize=(max(16, len(layer_experts) * 0.3), max(8, len(layers) * 0.4)))
        im = ax.imshow(heatmap, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        ax.set_yticks(range(len(layers)))
        short_names = [l.replace('model.layers.', 'L').replace('.mlp', '') for l in layers]
        ax.set_yticklabels(short_names, fontsize=8)
        ax.set_xlabel("Expert ID", fontsize=12)
        ax.set_ylabel("Layer", fontsize=12)
        ax.set_title(f"Expert Activation Heatmap — {task.upper()} (color = activation count)",
                      fontsize=14, fontweight='bold')

        ax.set_xticks(range(len(layer_experts)))
        ax.set_xticklabels(layer_experts, fontsize=6, rotation=90)

        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Activation Count", fontsize=11)
        plt.tight_layout()
        path = os.path.join(output_dir, f"expert_load_heatmap_{task}.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"[Visualization] Saved: {path}")

    # --- Plot 4: Load balance comparison across tasks ---
    fig, ax = plt.subplots(figsize=(10, 5))
    task_names = [t.upper() for t in tasks]
    cvs = [expert_load_data[t]["mean_cv"] for t in tasks]
    colors = cm.Set2(np.linspace(0, 1, len(tasks)))
    bars = ax.bar(task_names, cvs, color=colors, edgecolor='black')
    ax.set_ylabel("Coefficient of Variation (CV)")
    ax.set_title("Expert Load Balance Comparison Across Tasks", fontsize=14, fontweight='bold')
    ax.axhline(y=np.mean(cvs), color='red', linestyle='--', label=f'Mean CV={np.mean(cvs):.3f}')
    ax.legend()
    for bar, cv in zip(bars, cvs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{cv:.3f}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "load_balance_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Visualization] Saved: {path}")

    # --- Plot 5: Per-layer expert activation across tasks (one plot per layer) ---
    if len(tasks) >= 1:
        layer_plot_dir = os.path.join(output_dir, "per_layer_experts")
        os.makedirs(layer_plot_dir, exist_ok=True)

        # Collect all layers across all tasks
        all_layers = set()
        for task in tasks:
            all_layers.update(expert_load_data[task]["per_layer"].keys())
        all_layers = sorted(all_layers)

        # Collect all expert IDs across all tasks and layers
        all_expert_ids = set()
        for task in tasks:
            for layer in all_layers:
                all_expert_ids.update(
                    expert_load_data[task]["per_layer"].get(layer, {}).keys())
        all_expert_ids = sorted(all_expert_ids)

        if all_expert_ids and all_layers:
            colors = cm.tab10(np.linspace(0, 1, max(len(tasks), 10)))
            for layer in all_layers:
                fig, ax = plt.subplots(figsize=(16, 5))
                for ti, task in enumerate(tasks):
                    expert_counts = expert_load_data[task]["per_layer"].get(layer, {})
                    counts = [expert_counts.get(eid, 0) for eid in all_expert_ids]
                    ax.plot(all_expert_ids, counts, marker='o', markersize=3,
                            linewidth=1.2, color=colors[ti], alpha=0.8,
                            label=task.upper())

                short_name = layer.replace('model.layers.', 'L').replace('.mlp', '')
                ax.set_xlabel("Expert ID", fontsize=11)
                ax.set_ylabel("Activation Count", fontsize=11)
                ax.set_title(f"Expert Activation by Task — {short_name}",
                             fontsize=13, fontweight='bold')
                ax.legend(fontsize=9, loc='upper right')
                ax.set_xticks(all_expert_ids[::2] if len(all_expert_ids) > 32
                              else all_expert_ids)
                ax.tick_params(axis='x', labelsize=7, rotation=90)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                fname = f"{short_name}_expert_activation.png"
                path = os.path.join(layer_plot_dir, fname)
                plt.savefig(path, dpi=150, bbox_inches='tight')
                plt.close()

            print(f"[Visualization] Per-layer expert plots saved to: {layer_plot_dir}/ "
                  f"({len(all_layers)} layers)")

    print(f"\n[Visualization] All plots saved to: {output_dir}/")


# ============================================================
# 5. Main Inference and Analysis Pipeline
# ============================================================

def load_model(model_name: str, torch_dtype=torch.bfloat16, offload: bool = False):
    """Load the DeepSeek-MoE model and tokenizer with auto GPU/CPU offload."""
    print(f"\n[Loading] Model: {model_name}")
    print(f"[Loading] dtype: {torch_dtype}")

    # Auto-detect GPU memory
    if torch.cuda.is_available():
        gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[Loading] GPU: {torch.cuda.get_device_name(0)}, VRAM: {gpu_mem_gb:.1f} GB")
        if gpu_mem_gb < 35 and not offload:
            print(f"[Loading] WARNING: GPU has only {gpu_mem_gb:.1f}GB VRAM. "
                  f"DeepSeek-MoE 16B needs ~33GB in bf16. Auto-enabling CPU offload.")
            offload = True
    else:
        print("[Loading] No CUDA GPU detected. Loading on CPU (will be slow).")
        offload = True

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    load_kwargs = dict(
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )

    if offload:
        load_kwargs["device_map"] = "auto"
        load_kwargs["offload_folder"] = "offload_weights"
        if torch.cuda.is_available():
            gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
            load_kwargs["max_memory"] = {
                0: f"{int(gpu_mem_gb * 0.70)}GiB",
                "cpu": "64GiB",
            }
            print(f"[Loading] CPU offload enabled. GPU budget: {int(gpu_mem_gb * 0.70)}GiB")
    else:
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.generation_config = GenerationConfig.from_pretrained(model_name)
    model.generation_config.pad_token_id = model.generation_config.eos_token_id

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[Loading] Model loaded. Parameters: {total_params:.2f}B")
    print(f"[Loading] Device map: {getattr(model, 'hf_device_map', 'N/A')}")
    return model, tokenizer


def run_inference(model, tokenizer, prompt: str, max_new_tokens: int = 128,
                  is_chat: bool = False) -> str:
    """Run inference on a single prompt."""
    if is_chat:
        messages = [{"role": "user", "content": prompt}]
        input_tensor = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        )
        with torch.no_grad():
            outputs = model.generate(input_tensor.to(model.device), max_new_tokens=max_new_tokens)
        result = tokenizer.decode(outputs[0][input_tensor.shape[1]:], skip_special_tokens=True)
    else:
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(**inputs.to(model.device), max_new_tokens=max_new_tokens)
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return result


def run_analysis(model_name: str, tasks: List[str], max_new_tokens: int = 128,
                 output_dir: str = "expert_analysis_results", is_chat: bool = False,
                 offload: bool = False, use_standard: bool = False,
                 num_samples: int = 20):
    """Run the full expert load analysis pipeline.

    Args:
        use_standard: If True, load prompts from standard HuggingFace datasets
                      instead of builtin TASK_PROMPTS.
        num_samples: Number of samples per task when using standard datasets.
    """

    if use_standard:
        print(f"\n[Config] Using STANDARD DATASETS ({num_samples} samples per task)")
    else:
        print(f"\n[Config] Using BUILTIN prompts")

    # Step 1: Load model
    model, tokenizer = load_model(model_name, offload=offload)

    # Step 2: Initialize expert monitor
    monitor = DeepSeekMoEExpertMonitor(model)

    # Step 3: Run inference for each task type
    results = {}
    for task in tasks:
        available = list(STANDARD_DATASETS.keys()) if use_standard else list(TASK_PROMPTS.keys())
        if task not in available:
            print(f"[Warning] Unknown task: {task}. Available: {available}. Skipping.")
            continue

        try:
            prompts = get_prompts_for_task(task, use_standard=use_standard,
                                           num_samples=num_samples)
        except Exception as e:
            print(f"[Error] Failed to load prompts for task '{task}': {e}")
            continue

        if not prompts:
            print(f"[Warning] No prompts loaded for task '{task}'. Skipping.")
            continue
        print(f"\n{'=' * 60}")
        print(f"Running Task: {task.upper()} ({len(prompts)} prompts)")
        print(f"{'=' * 60}")

        monitor.start_recording(task)

        task_results = []
        for i, prompt in enumerate(prompts):
            print(f"\n  [{task}][{i + 1}/{len(prompts)}] Prompt: {prompt[:80]}...")
            start_time = time.time()

            response = run_inference(model, tokenizer, prompt,
                                     max_new_tokens=max_new_tokens, is_chat=is_chat)

            elapsed = time.time() - start_time
            print(f"  Response ({elapsed:.1f}s): {response[:120]}...")

            task_results.append({
                "prompt": prompt,
                "response": response,
                "time": elapsed,
            })

        monitor.stop_recording()
        results[task] = task_results

    # Step 4: Compute expert load statistics
    print("\n\n" + "=" * 70)
    print("EXPERT LOAD ANALYSIS RESULTS")
    print("=" * 70)

    expert_load = monitor.compute_expert_load()

    for task, data in expert_load.items():
        print(f"\n--- {task.upper()} ---")
        print(f"  Total records captured: {data['num_records']}")
        print(f"  Total tokens processed: {data['total_tokens']}")
        print(f"  Mean CV (across layers): {data['mean_cv']:.4f}")
        print(f"  Layers with data: {len(data['per_layer'])}")
        # Show per-layer summary (top/bottom experts per layer)
        per_layer_cv = data.get('per_layer_cv', {})
        most_imbalanced = sorted(per_layer_cv.items(), key=lambda x: -x[1])[:3]
        most_balanced = sorted(per_layer_cv.items(), key=lambda x: x[1])[:3]
        print(f"  Most imbalanced layers: {[(l.replace('model.layers.','L').replace('.mlp',''), f'{cv:.3f}') for l, cv in most_imbalanced]}")
        print(f"  Most balanced layers:   {[(l.replace('model.layers.','L').replace('.mlp',''), f'{cv:.3f}') for l, cv in most_balanced]}")

    # Step 5: Save results
    os.makedirs(output_dir, exist_ok=True)

    # Save raw data
    save_data = {
        "model_name": model_name,
        "tasks": tasks,
        "expert_load": {},
        "inference_results": {},
    }
    for task in expert_load:
        save_data["expert_load"][task] = {
            "per_layer": {layer: {str(k): v for k, v in experts.items()}
                          for layer, experts in expert_load[task]["per_layer"].items()},
            "per_layer_cv": expert_load[task]["per_layer_cv"],
            "mean_cv": expert_load[task]["mean_cv"],
            "total_tokens": expert_load[task]["total_tokens"],
            "num_records": expert_load[task]["num_records"],
        }
    for task in results:
        save_data["inference_results"][task] = [
            {"prompt": r["prompt"], "response": r["response"], "time": r["time"]}
            for r in results[task]
        ]

    json_path = os.path.join(output_dir, "expert_analysis_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    print(f"\n[Save] Raw data saved to: {json_path}")

    # Step 6: Visualize
    visualize_expert_loads(expert_load, output_dir)

    # Cleanup
    monitor.remove_hooks()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {output_dir}/")
    print("=" * 70)

    return expert_load, results


# ============================================================
# 6. Entry Point
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="DeepSeek-MoE Expert Load Analysis")
    parser.add_argument("--model_name", type=str,
                        default="/home/jiangcx/DeepSeek-MoE/models/deepseek-moe-16b-base",
                        help="HuggingFace model name or local path")
    parser.add_argument("--task", type=str, default="all",
                        choices=["all", "code", "math", "translation", "qa",
                                 "summarization", "reasoning"],
                        help="Task type to analyze (default: all)")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Max new tokens to generate per prompt")
    parser.add_argument("--output_dir", type=str, default="expert_analysis_results",
                        help="Output directory for results")
    parser.add_argument("--chat", action="store_true",
                        help="Use chat mode (for deepseek-moe-16b-chat model)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"],
                        help="Model dtype")
    parser.add_argument("--offload", action="store_true",
                        help="Enable CPU offload for GPUs with < 40GB VRAM (auto-detected)")
    parser.add_argument("--dataset", type=str, default="builtin",
                        choices=["builtin", "standard"],
                        help="Prompt source: 'builtin' (hand-written) or 'standard' (HuggingFace datasets)")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Number of samples per task when using --dataset standard (default: 20)")

    args = parser.parse_args()

    use_standard = (args.dataset == "standard")

    if args.task == "all":
        tasks = list(STANDARD_DATASETS.keys()) if use_standard else list(TASK_PROMPTS.keys())
    else:
        tasks = [args.task]

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    run_analysis(
        model_name=args.model_name,
        tasks=tasks,
        max_new_tokens=args.max_new_tokens,
        output_dir=args.output_dir,
        is_chat=args.chat,
        offload=args.offload,
        use_standard=use_standard,
        num_samples=args.num_samples,
    )


if __name__ == "__main__":
    main()
