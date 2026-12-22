# Handling Extremely Large Numerical Datasets with Dask

Companion code and 1-hour laboratory challenge for the Master's lecture in **Computational Engineering**.

## 1. Environment Setup

Create or activate a Python 3.10+ environment and install the required packages:

```bash
pip install -r requirements.txt
```

## 2. Folder Structure

```text
dask_student_materials/
├── README.md
├── requirements.txt
├── mem_guard.py                 # Cross-OS peak RAM monitor (Windows / macOS / Linux)
├── lab_starter.py               # 1-hour lab challenge template (complete the TODOs!)
└── examples/                    # Runnable scripts from the lecture slides
    ├── 01_dask_syntax_and_chunks.py
    ├── 02_vector_sum_and_dag.py
    ├── 03_matrix_vector_mult.py
    ├── 04_matrix_matrix_mult.py
    └── 05_memory_control_and_multi_compute.py
```

## 3. Running the Lecture Examples

Each script in `examples/` corresponds directly to a section of the lecture slides and prints detailed explanations to the terminal:

```bash
python examples/01_dask_syntax_and_chunks.py
python examples/02_vector_sum_and_dag.py
python examples/03_matrix_vector_mult.py
python examples/04_matrix_matrix_mult.py
python examples/05_memory_control_and_multi_compute.py
```

## 4. The 1-Hour Lab Challenge (`lab_starter.py`)

Your goal is to solve an ordinary least-squares linear regression problem on a synthetic dataset `X` of shape `(2_500_000, 80)` (`float64`, **1.60 GB** raw matrix size) while keeping **total process Peak RSS strictly below 350 MB**.

1. Run the starter script first to observe why naive NumPy fails the memory cap:
   ```bash
   python lab_starter.py --run-naive
   ```
   *(Warning: only run `--run-naive` if your machine has at least 4 GB of free RAM.)*
2. The completed `lab_starter.py` uses chunked Dask arrays, a single worker, and
   one shared `dask.compute(...)` call to solve the normal equations without
   materializing the full matrix in memory.
3. Run the out-of-core Dask implementation:
   ```bash
   python lab_starter.py
   ```
   You pass the challenge when **both** the relative L2 weight error check (`< 1e-3`) and the Peak RSS memory check (`<= 350.0 MB`) report `[PASS]`.
