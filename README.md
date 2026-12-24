# HPC Preprocessing Pipeline

A high-throughput text preprocessing engine written in **C** with **OpenMP** (and **MPI** in progress) designed to accelerate document chunking, alphanumeric cleaning, and 64-bit FNV-1a token hashing compared to a pure Python baseline.

Built as a foundational High Performance Computing (HPC) preprocessing stage for downstream Retrieval-Augmented Generation (RAG) and vector indexing pipelines.

---

## Key Features

- **Serial I/O, Parallel Compute Separation:** Reads the entire input document into memory once to isolate and accurately measure pure compute scaling with `omp_get_wtime()`.
- **Sliding-Window Chunking:** Splits raw text into **500-byte chunks** with a **50-byte overlap** (450-byte step size) to preserve boundary context.
- **Alphanumeric Cleaning & Normalization:** Lowercases and filters characters in parallel across chunks.
- **64-bit FNV-1a Token Hashing:** Computes deterministic 64-bit FNV-1a hashes per chunk for fast indexing and deduplication.
- **Static OpenMP Scheduling:** Distributes chunks evenly across threads using `#pragma omp parallel for schedule(static)`.

---

## Benchmarks

Tested on `data/big_doc.txt` (**124,623 chunks**) on a local Windows laptop (GCC / MinGW-w64):

| Implementation | Threads | Compute Time | Speedup vs Python |
| :--- | :---: | :---: | :---: |
| Python Baseline | 1 | 16.8211 s | 1.0x |
| C + OpenMP | 1 | 0.312 s | ~53.9x |
| C + OpenMP | 4 | **0.167 s** | **~100.7x** |

*Note: Only the OpenMP compute phase is compared above against the matching Python processing baseline.*

---
