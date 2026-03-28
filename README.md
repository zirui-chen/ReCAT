

# RAA: Relation-Aware Attention for Decoder-Native Graph Foundation Models

PyTorch / PyG implementation of **RAA**, a sparse relation-conditioned graph-attention correction for frozen decoder-only language models.

RAA enables typed knowledge-graph edges to modify **what information is transmitted** during causal self-attention, rather than only changing **how much attention** a neighbor receives.

## Overview

Decoder-only Transformers are strong generative models, but they do not natively support typed graph edges. Existing KG–LM integration strategies usually fall into three groups:

1. **Graph textualization**: serialize triples into text and rely on the LM to recover structure;
2. **Attention-bias methods**: inject scalar structural biases into attention logits;
3. **LM–GNN hybrids**: add a separate graph neural network module.

These approaches each address part of the problem, but none directly lets relation types transform the **content** passed along an edge inside decoder self-attention.

**RAA** addresses this limitation by inserting a sparse, relation-conditioned correction into the final layers of a frozen decoder backbone. For each typed edge in a local KG subgraph, RAA applies shared low-rank transformations to sender **Key** and **Value** vectors inside causal self-attention. This yields a decoder-native mechanism for graph reasoning without introducing a separate GNN stack into the model core.

With a frozen **Qwen3-0.6B** backbone, RAA adds only **3.2M** trainable parameters and supports both:

- **ranking tasks** such as inductive KG completion and multi-hop KGQA, and
- **generation tasks** such as KG-to-text generation.

## Highlights

- **Decoder-native graph reasoning**  
  RAA operates *inside* causal self-attention rather than as an external GNN sidecar.

- **Relation-conditioned transport**  
  Different relation types produce different transformed Key/Value content for the same sender token.

- **Sparse and efficient**  
  The correction is applied only on anchor tokens and only in the final decoder layers.

- **Frozen backbone**  
  The decoder, tokenizer, and LM head remain frozen; only lightweight transport factors, biases, gates, anchor embeddings, and task heads are trained.

- **Unified ranking + generation interface**  
  The same architecture supports entity ranking and free-form text generation.

## Model at a Glance

RAA follows four steps:

1. **Serialize graph, evidence, and query** into an anchorized source prefix;
2. **Compile a sparse typed edge list** over anchor positions;
3. **Apply relation-conditioned low-rank Key/Value transport** inside selected decoder layers;
4. **Use the same decoder** for either ranking or generation.

### Default paper configuration

- Backbone: **Qwen3-0.6B** (frozen)
- Decoder layers: 24
- RAA applied to top: **4 layers**
- Low-rank transport dimension: **8**
- Hidden size: **1024**
- Max local subgraph size: **64 triples**
- Subgraph radius: **2 hops**
- Trainable parameters: **~3.2M**

## Main Results

Using the same frozen 0.6B decoder backbone and matched training setup, RAA consistently improves over textualization-only and additive-bias baselines.

| Task                   |                   Metric | Text-only | Bias-only | GNN-sidecar |       RAA |
| ---------------------- | -----------------------: | --------: | --------: | ----------: | --------: |
| FB15k-237 Inductive v1 |                      MRR |     0.301 |     0.338 |       0.408 | **0.421** |
| WebQSP                 |          Exact Match (%) |      62.4 |      65.8 |        70.5 |  **72.1** |
| WebNLG 3.0             |      Triple Coverage (%) |      80.6 |      83.1 |        84.8 |  **87.4** |
| WebNLG 3.0             | Hallucination Rate (%) ↓ |       7.2 |       6.1 |         5.5 |   **4.8** |

Key takeaway: the largest gains come from allowing typed edges to transform the **content** that attention transmits, not merely from changing attention weights.

---

# Installation

This repository follows the same runtime environment as the original codebase.

RAA is implemented with **Python 3.9**, **PyTorch 2.1**, and **PyG 2.4**.

## From Conda

```bash
conda install pytorch=2.1.0 pytorch-cuda=11.8 cudatoolkit=11.8 pytorch-scatter=2.1.2 pyg=2.4.0 -c pytorch -c nvidia -c pyg -c conda-forge
conda install ninja easydict pyyaml -c conda-forge
```

## From Pip

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118
pip install torch-scatter==2.1.2 torch-sparse==0.6.18 torch-geometric==2.4.0 -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install ninja easydict pyyaml
```

### Optional compiled kernels

If your current codebase inherits optional custom operators from the original implementation (e.g. `rspmm` or related sparse kernels), compile them exactly as in the original repository setup.

### Backbone requirement

RAA uses a **frozen decoder-only LM backbone**. In the paper, this is **Qwen3-0.6B**.  
Please make sure the backbone path or model name is correctly specified in your YAML config or local environment.

---

# Checkpoints

A RAA checkpoint stores only the **trainable adaptation parameters**, while the decoder backbone remains frozen and is loaded separately.

A typical checkpoint includes:

- relation-conditioned low-rank transport factors
- structural bias table
- anchor embeddings
- scalar gates
- ranking or generation head parameters

Example checkpoint naming convention:

- `RAA_fb15k237_v1.pth`
- `RAA_webqsp.pth`
- `RAA_webnlg.pth`

Place checkpoints under `ckpts/` or provide the full path via `--ckpt`.

---

# Run Training and Evaluation

The command-line interface follows the same style as the original repository.  
The main entry points are:

- `script/run.py` — run a single experiment
- `script/run_many.py` — run multiple experiments sequentially
- `script/pretrain.py` — optional long-run training entry if your codebase keeps the original structure

> Note: unlike ULTRA-style zero-shot KG transfer, **RAA is a PEFT-style adaptation on top of a frozen decoder backbone**.  
> In this repo:
>
> - `--epochs 0` means **evaluation-only** using an existing RAA checkpoint;
> - `--ckpt null` means **start training a new RAA module** from scratch on top of the frozen backbone.

## Run a single experiment

The `run.py` command uses the following arguments:

- `-c <yaml config>`: path to the YAML config
- `--dataset`: dataset name
- `--version`: dataset version if applicable (e.g. inductive splits)
- `--epochs`: number of epochs to train; `0` means evaluation-only
- `--bpe`: batches per epoch; set `null` to use the full dataloader length
- `--gpus`: GPU devices, e.g. `[0]`, `[0,1]`, or `null` for CPU
- `--ckpt`: path to a trained RAA checkpoint; use `null` to start training from scratch

### Example: evaluate on FB15k-237 Inductive v1

```bash
python script/run.py -c config/inductive/inference.yaml \
  --dataset FB15k237Inductive \
  --version v1 \
  --epochs 0 \
  --bpe null \
  --gpus [0] \
  --ckpt /path/to/ckpts/recat_fb15k237_v1.pth
```

### Example: train RAA on FB15k-237 Inductive v1

```bash
python script/run.py -c config/inductive/train.yaml \
  --dataset FB15k237Inductive \
  --version v1 \
  --epochs 50 \
  --bpe null \
  --gpus [0] \
  --ckpt null
```

### Example: train/evaluate on WebQSP

```bash
python script/run.py -c config/kgqa/train.yaml \
  --dataset WebQSP \
  --epochs 50 \
  --bpe null \
  --gpus [0] \
  --ckpt null
```

```bash
python script/run.py -c config/kgqa/inference.yaml \
  --dataset WebQSP \
  --epochs 0 \
  --bpe null \
  --gpus [0] \
  --ckpt /path/to/ckpts/recat_webqsp.pth
```

### Example: train/evaluate on WebNLG

```bash
python script/run.py -c config/generation/train.yaml \
  --dataset WebNLG \
  --epochs 50 \
  --bpe null \
  --gpus [0] \
  --ckpt null
```

```bash
python script/run.py -c config/generation/inference.yaml \
  --dataset WebNLG \
  --epochs 0 \
  --bpe null \
  --gpus [0] \
  --ckpt /path/to/ckpts/recat_webnlg.pth
```

> If your repository keeps the original config layout, simply replace the config paths above with your actual YAML files.

---

## Run many experiments

`run_many.py` can evaluate several datasets or dataset versions sequentially and dump results into a CSV file.

Arguments:

- `-c <yaml config>`: full path to the YAML config
- `-d, --datasets`: comma-separated dataset list
- `--ckpt`: full path to the RAA checkpoint
- `--gpus`: same as in `run.py`
- `--reps`: number of random-seed repeats
- `--epochs`: evaluation-only with `0`, training otherwise
- `--bpe`: batches per epoch

### Example: evaluate multiple inductive splits

```bash
python script/run_many.py \
  -c /path/to/config/inductive/inference.yaml \
  --gpus [0] \
  --ckpt /path/to/ckpts/recat_fb15k237_v1.pth \
  -d FB15k237Inductive:v1,FB15k237Inductive:v2,FB15k237Inductive:v3,FB15k237Inductive:v4
```

### Example: run repeated training/evaluation with different seeds

```bash
python script/run_many.py \
  -c /path/to/config/inductive/train.yaml \
  --gpus [0] \
  --ckpt null \
  --reps 3 \
  --epochs 50 \
  -d FB15k237Inductive:v1
```

---

# Recommended Paper Settings

The paper uses the following default setup:

- Backbone: **Qwen3-0.6B**, frozen
- RAA on layers: **21–24**
- Low-rank dimension: **8**
- Max sequence length: **512**
- Max triples per local subgraph: **64**
- Subgraph hops: **2**
- Optimizer: **AdamW**
- Learning rate: **2e-4**
- Weight decay: **1e-2**
- Epochs: **50**
- Auxiliary relation loss weight: **0.1**
- Mixed precision: **bfloat16**
- Hardware: **2 × H100-80GB**

If you expose these options in YAML, these are the values used in the paper.

---

# Datasets

The paper evaluates RAA on three tasks:

## 1. Inductive Knowledge Graph Completion

- Dataset: **FB15k-237 Inductive v1**
- Metric: **MRR / Hits@1 / Hits@10**
- Task: rank candidate entities for queries of the form `(h, r, ?)` in a local subgraph

## 2. Multi-Hop Knowledge Graph Question Answering

- Dataset: **WebQSP**
- Metric: **Exact Match (EM)**
- Task: rank candidate answer entities from a 2-hop local subgraph around the topic entity

## 3. Knowledge-Graph-to-Text Generation

- Dataset: **WebNLG 3.0**
- Metrics:
  - **BLEU**
  - **BERTScore F1**
  - **Triple Coverage**
  - **Hallucination Rate**
- Task: generate a natural-language description from an input KG

## Adding custom datasets

The data pipeline can be extended to other multi-relational graphs or graph-grounded text tasks.

For a new dataset, you typically need:

- a graph loader
- query / evidence serialization
- anchor token mapping
- local subgraph extraction
- edge-list compilation over anchor positions
- task-specific evaluation logic

If your repo inherits the original dataset abstraction, you can follow the same dataset registration pattern and plug RAA into the existing loaders.
