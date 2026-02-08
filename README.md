


# 🚀 High-Performance RAG Chatbot (Latency-Optimized)

## 📌 Overview

This project implements a **high-performance Retrieval-Augmented Generation (RAG) chatbot** designed with a primary focus on **minimizing inference latency through system optimization**.

The chatbot retrieves context from local documents (TXT/PDF books), injects that context into a prompt, and generates grounded answers using a quantized HuggingFace language model.

All configurable parameters — including model settings, chunk sizes, and optimization levels — are separated from logic using a YAML configuration system.

The system benchmarks and compares performance **before and after optimization** by measuring:

* Response latency (ms)
* Memory usage (MB)

This project demonstrates practical understanding of:

* RAG system architecture
* LLM optimization techniques
* Config-driven software design
* Performance evaluation

---

## 🧠 What is RAG?

Traditional LLM:

```
User Question → Model → Answer
```

RAG System:

```
User Question
      ↓
Vector Retrieval
      ↓
Relevant Context
      ↓
LLM Generation
      ↓
Grounded Answer
```

This reduces hallucination and enables domain-specific knowledge.

---

## 🏗️ System Architecture

```
                ┌─────────────────────┐
                │   Local Documents   │
                └─────────┬───────────┘
                          │
                    Document Loader
                          │
                    Text Chunking
                          │
                      Embeddings
                          │
                    Chroma Vector DB
                          │
User Query ──► Query Embedding
                          │
                     Similarity Search
                          │
                     Top-k Retrieval
                          │
                     Prompt Assembly
                          │
                 Quantized LLM Inference
                          │
                        Response
```

---

## 📁 Project Structure

```
project/
│
├── main.py
├── rag_engine.py
├── utils.py
├── config.yaml
│
├── documents/
│   └── Books/
│
└── chroma_db/
```

### main.py

Controls experiment execution:

* Loads configuration
* Runs baseline inference
* Runs optimized inference
* Measures latency and memory
* Prints comparison report

---

### rag_engine.py

Core intelligence module:

* Loads documents (.txt + .pdf)
* Splits into chunks
* Generates embeddings
* Builds/loads vector DB
* Loads LLM with quantization
* Constructs RAG pipeline
* Handles user queries

---

### utils.py

Infrastructure utilities:

* YAML configuration loader
* Performance monitoring tools
* Memory and latency measurement

---

### config.yaml

Central configuration file:

Separates logic from parameters:

* Model selection
* Chunk size
* Retrieval depth
* Quantization settings
* Paths

Enables reproducibility and easy tuning.

---

## ⚡ Optimization Technique Implemented

### 4-bit Quantization

Model weights are stored using reduced precision:

| Standard | Optimized |
| -------- | --------- |
| 32-bit   | 4-bit     |

### Benefits

* Reduced RAM usage
* Faster inference
* Lower compute cost

### Tradeoff

* Minor precision loss

---

## 📊 Performance Benchmark

The system compares:

### Baseline

* Full precision model

### Optimized

* 4-bit quantized model

Measured metrics:

* Response latency (ms)
* Memory consumption (MB)

Example output:

```
Baseline Latency : 820 ms
Optimized Latency: 510 ms

Baseline RAM : 1450 MB
Optimized RAM: 620 MB

Latency ↓ 37%
Memory ↓ 57%
```

---

## ⚙️ Configuration Parameters

### Retrieval Settings

| Parameter       | Effect                   |
| --------------- | ------------------------ |
| chunk_size      | Context granularity      |
| chunk_overlap   | Continuity across chunks |
| k_docs          | Retrieval depth          |
| embedding_model | Semantic quality         |

---

### Model Settings

| Parameter   | Effect            |
| ----------- | ----------------- |
| model_name  | Accuracy vs speed |
| max_tokens  | Output length     |
| temperature | Creativity        |

---

### Optimization Settings

| Parameter            | Effect              |
| -------------------- | ------------------- |
| quantization.enabled | Latency & memory    |
| compute_dtype        | Numerical precision |

---

## 🛠 Installation

### 1️⃣ Clone repo

```bash
git clone <repo>
cd project
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Build vector index + run benchmark

```bash
python main.py
```

---

## 📚 Adding Documents

Place files into:

```
documents/Books/
```

Supported formats:

* .txt
* .pdf

Then delete:

```
chroma_db/
```

and rerun.

---

## 🔬 Hyperparameter Tuning

Latency can be further reduced by adjusting:

* Lower `k_docs`
* Smaller `chunk_size`
* Reduced `max_tokens`
* Smaller model

Quality can be improved via:

* Better embeddings
* Larger chunks
* Higher retrieval depth

---

## 🚀 Future Improvements

* Hybrid retrieval (BM25 + vectors)
* Reranking models
* Streaming generation
* Incremental indexing
* GPU batching
* Async pipeline execution

---

## 🎯 Learning Outcomes

This project demonstrates:

* Practical RAG construction
* Vector database usage
* Embedding generation
* Quantization optimization
* Config-driven design
* Performance benchmarking

---

## 👨‍💻 Author

Malay Kumar Jain

---
