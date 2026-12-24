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

| Implementation | Threads | I/O Time | Compute Time | Total Time | Compute Speedup vs Python |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Python Baseline | 1 | 0.0217 s | 15.3833 s | 15.4052 s | 1.0x |
| C + OpenMP | 1 | 0.0380 s | 0.3970 s | 0.4350 s | ~38.7x |
| C + OpenMP | 2 | 0.0310 s | 0.3200 s | 0.3520 s | ~48.1x |
| C + OpenMP | 4 | 0.0280 s | **0.1580 s** | 0.1860 s | **~97.4x** |
| C + OpenMP | 8 | 0.0220 s | **0.1580 s** | **0.1800 s** | **~97.4x** |

*Note: Compute speedup peaks around 4 threads (`0.158 s`), likely matching the physical core limit / memory bandwidth saturation on the local laptop.*

---

## Project Structure

```text
hpc-preprocessing-pipeline/
├── src/
│   ├── chunker_omp.c       # OpenMP parallel chunking & FNV-1a hashing (Stage 1)
│   └── chunker_mpi.c       # Distributed MPI implementation (Stage 2 - In Progress)
├── benchmarks/
│   └── baseline.py         # Pure Python baseline for comparison
├── data/                   # Place big_doc.txt here (ignored by Git)
├── .gitignore
└── README.md
