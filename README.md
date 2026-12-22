# Parallel & GPU Computing Lab

## Experiment 8: Mixed Precision Model Training (FP32 vs AMP)

This experiment evaluates standard FP32 training against Automatic Mixed Precision (AMP) using PyTorch on an NVIDIA GeForce RTX 5060 Ti GPU.

A four-layer Convolutional Neural Network (CNN) is trained on the CIFAR-10 dataset using eight different batch sizes ranging from 32 to 4096.

The experiment compares training time, GPU memory consumption, classification accuracy and performance improvements achieved through mixed precision.

---

## Table of Contents

1. Executive Summary
2. Aim and Objectives
3. Mixed Precision Concepts
4. Hardware and Software Configuration
5. Neural Network Architecture
6. Repository Structure
7. Implementation Details
8. Execution Procedure
9. Execution Evidence and Screenshots
10. Experimental Results
11. Performance Visualizations
12. Discussion Questions
13. Conclusion
14. Technologies Used

---

## 1. Executive Summary

The experiment compares two training approaches:

- **FP32:** Standard 32-bit floating-point training.
- **AMP:** Automatic Mixed Precision using FP16 computation and FP32 master weights.

The experiment uses CIFAR-10 with 50,000 training images and 10,000 testing images.

### Key Results

| Metric | FP32 | AMP |
|---|---:|---:|
| Batch 128 Average Epoch Time | 5.84 s | 3.57 s |
| Batch 128 Peak Memory | 1,018 MB | 769 MB |
| Batch 128 Test Accuracy | 66.20% | 66.48% |
| Batch 4096 Average Epoch Time | 41.01 s | 3.54 s |
| Batch 4096 Peak Memory | 13,254 MB | 9,555 MB |
| Batch 4096 Test Accuracy | 56.34% | 56.68% |

### Major Findings

1. AMP achieved 1.40×–1.72× speedup for batch sizes 64–2048.
2. At batch size 4096, AMP achieved 11.58× speedup.
3. Peak GPU memory savings ranged from 24.39% to 57.74%.
4. AMP maintained comparable classification accuracy at larger batch sizes.
5. Gradient scaling helped prevent FP16 gradient underflow.

---

## 2. Aim and Objectives

### Aim

To train a convolutional neural network using standard FP32 and Automatic Mixed Precision on a CUDA GPU and compare training performance across different batch sizes.

### Objectives

- Understand FP32 and FP16 floating-point formats.
- Implement Automatic Mixed Precision using PyTorch.
- Understand the purpose of `torch.autocast`.
- Implement gradient scaling using `torch.amp.GradScaler`.
- Evaluate different batch sizes.
- Measure training time and GPU memory consumption.
- Compare classification accuracy.
- Analyse Tensor Core acceleration.
- Identify memory limitations at larger batch sizes.

---

## 3. Mixed Precision Concepts

### 3.1 FP32 Training

FP32 uses 32-bit floating-point values for model computations.

Characteristics:

- Higher numerical precision.
- Greater memory consumption.
- Standard floating-point computation.
- Serves as the baseline for comparison.

### 3.2 FP16 Training

FP16 uses 16-bit floating-point values.

Advantages:

- Lower memory consumption.
- Reduced memory bandwidth requirements.
- Hardware acceleration using NVIDIA Tensor Cores.

However, FP16 has a smaller numerical range and can cause gradient underflow.

### 3.3 Automatic Mixed Precision (AMP)

AMP automatically selects appropriate precision for different operations.

The experiment uses:

```python
with torch.autocast(
    device_type="cuda",
    dtype=torch.float16
):
    output = model(inputs)
    loss = criterion(output, targets)
```

Compute-intensive layers such as convolution and linear operations use FP16 where appropriate, while sensitive operations retain FP32 precision.

### 3.4 Gradient Scaling

The experiment uses `torch.amp.GradScaler` to reduce gradient underflow during FP16 training.

```python
scaler = torch.amp.GradScaler("cuda")

scaler.scale(loss).backward()

scaler.step(optimizer)

scaler.update()
```

Gradient scaling multiplies the loss before backpropagation and unscales gradients before optimizer updates.

### 3.5 Batch Size Scaling

Batch size determines how many training samples are processed in one iteration.

Larger batches can improve GPU utilization but increase activation memory requirements.

The experiment evaluates:

```text
32, 64, 128, 256, 512, 1024, 2048, 4096
```

---

## 4. Hardware and Software Configuration

### Hardware

| Parameter | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| VRAM | 16,311 MiB |
| Compute Capability | 12.0 |
| CUDA Architecture | sm_120 |
| Tensor Cores | Enabled |

### Software

| Software | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| CUDA | GPU acceleration |
| torchvision | CIFAR-10 dataset |
| Matplotlib | Performance visualization |
| NumPy | Numerical operations |
| pandas | Benchmark result processing |

### Dataset

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Dimensions | 32 × 32 |
| Channels | 3 |
| Classes | 10 |

---

## 5. Neural Network Architecture

The experiment uses a four-layer Convolutional Neural Network.

### Architecture

| Layer | Operation | Output Channels |
|---|---|---:|
| 1 | Conv2d + BatchNorm2d + ReLU | 64 |
| 2 | Conv2d + BatchNorm2d + ReLU | 128 |
| 3 | Conv2d + BatchNorm2d + ReLU | 256 |
| 4 | Conv2d + BatchNorm2d + ReLU | 256 |
| 5 | AdaptiveAvgPool2d | 256 |
| 6 | Linear Classifier | 10 |

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Epochs per Run | 5 |
| Warm-up | First epoch excluded from average epoch time |
| Loss Function | Cross Entropy Loss |
| Training Modes | FP32 and AMP |

---

## 6. Repository Structure

```text
Experiment_8/
│
├── README.md
│
├── data/
│   └── results.csv
│
├── docs/
│   └── Experiment8_Mixed_Precision_Lab_Manual.pdf
│
├── images/
│   ├── 01_lab_common_setup.png
│   ├── 02_step2_fp32_batch128.png
│   ├── 03_step3_see_autocast.png
│   ├── 04_step3_amp_batch128.png
│   ├── 05_step4_sweep_fp32_32_to_256.png
│   ├── 06_step4_sweep_amp_32_to_256.png
│   ├── 07_step4_sweep_512_to_2048.png
│   ├── 08_step4_sweep_4096.png
│   ├── 09_step4_sweep_8192_attempt.png
│   ├── 10_step5_compare_table.png
│   ├── 11_step5_compare_improvements.png
│   ├── comparison.jpg
│   ├── performance_comparison_dashboard.png
│   ├── amp_speedup_and_memory_savings.png
│   └── batch_scaling_time_and_memory.png
│
├── scripts/
│   └── generate_charts.py
│
├── src/
│   ├── lab_common.py
│   ├── step0_check.py
│   ├── step2_fp32.py
│   ├── step3_amp.py
│   ├── step3_see_autocast.py
│   ├── step4_batch_sweep.py
│   └── step5_compare.py
│
└── .gitignore
```

### Source File Description

| File | Description |
|---|---|
| `lab_common.py` | Shared training module, CNN architecture and dataset loading |
| `step0_check.py` | Checks GPU, CUDA and Tensor Core availability |
| `step2_fp32.py` | Executes standard FP32 training |
| `step3_amp.py` | Executes AMP training |
| `step3_see_autocast.py` | Verifies autocast computation precision |
| `step4_batch_sweep.py` | Evaluates multiple batch sizes |
| `step5_compare.py` | Compares FP32 and AMP results |
| `generate_charts.py` | Generates performance charts |
| `results.csv` | Stores experimental measurements |

---

## 7. Implementation Details

### 7.1 Shared Training Module

The shared module implements:

- CIFAR-10 dataset loading.
- GPU-resident data processing.
- CNN model definition.
- FP32 training loop.
- AMP training loop.
- Training time measurement.
- Peak GPU memory tracking.
- Test accuracy calculation.
- CSV result logging.

### 7.2 FP32 Baseline

The baseline executes the neural network using standard FP32 operations.

It provides reference measurements for:

- Training time.
- Peak GPU memory.
- Classification accuracy.

### 7.3 AMP Implementation

The AMP implementation combines:

- `torch.autocast`
- `torch.amp.GradScaler`
- FP16 compute operations.
- FP32 master weights.
- FP32 optimizer state.

This reduces activation memory requirements and allows Tensor Core acceleration.

### 7.4 Batch Size Sweep

The batch sweep evaluates both FP32 and AMP for:

```text
32, 64, 128, 256, 512, 1024, 2048, 4096
```

The sweep records:

- Average epoch time.
- Total training time.
- Peak allocated GPU memory.
- Final test accuracy.
- Speedup.
- Memory savings.
- Accuracy difference.

An additional batch size 8192 attempt is included as an experimental memory-limit check.

---

## 8. Execution Procedure

### Step 1: Verify GPU Environment

```bash
python src/step0_check.py
```

### Step 2: Run FP32 Baseline

```bash
python src/step2_fp32.py
```

### Step 3: Verify Automatic Mixed Precision

```bash
python src/step3_see_autocast.py
```

### Step 4: Run AMP Training

```bash
python src/step3_amp.py
```

### Step 5: Run Batch Size Sweep

```bash
python src/step4_batch_sweep.py
```

### Step 6: Compare FP32 and AMP

```bash
python src/step5_compare.py
```

### Step 7: Generate Performance Charts

```bash
python scripts/generate_charts.py
```

---

## 9. Execution Evidence and Screenshots

### 9.1 Environment and Shared Module Verification

The GPU environment and CIFAR-10 dataset are verified.

![Lab Common Setup](images/01_lab_common_setup.png)

### 9.2 FP32 Baseline Training

The FP32 implementation is evaluated at batch size 128.

- Average epoch time: 6.25 seconds.
- Total training time: 48.80 seconds.
- Test accuracy: 63.97%.
- Peak GPU memory: 4,958 MB.

![FP32 Baseline](images/02_step2_fp32_batch128.png)

### 9.3 Autocast Precision Verification

The experiment confirms that model weights remain FP32 while selected output computations use FP16.

![Autocast Verification](images/03_step3_see_autocast.png)

### 9.4 AMP Training

The AMP implementation is evaluated at batch size 128.

- Average epoch time: 3.57 seconds.
- Total training time: 32.39 seconds.
- Test accuracy: 66.45%.
- Peak GPU memory: 2,159 MB.

![AMP Training](images/04_step3_amp_batch128.png)

### 9.5 Batch Size Sweep

The experiment evaluates FP32 and AMP for batch sizes ranging from 32 to 4096.

| FP32 Batch Sweep | AMP Batch Sweep |
|---|---|
| ![FP32 Sweep](images/05_step4_sweep_fp32_32_to_256.png) | ![AMP Sweep](images/06_step4_sweep_amp_32_to_256.png) |

**Larger Batch Size Results**

| Batch Sizes 512–2048 | Batch Size 4096 |
|---|---|
| ![Sweep 512 to 2048](images/07_step4_sweep_512_to_2048.png) | ![Sweep 4096](images/08_step4_sweep_4096.png) |

### 9.6 Batch Size 8192 Attempt

An additional batch size 8192 experiment was attempted to examine memory limitations.

![8192 Batch Attempt](images/09_step4_sweep_8192_attempt.png)

### 9.7 Final Comparison Output

The final comparison script generates an experimental table and performance improvement summary.

| Final Comparison Table | AMP Improvements |
|---|---|
| ![Comparison Table](images/10_step5_compare_table.png) | ![AMP Improvements](images/11_step5_compare_improvements.png) |

---

## 10. Experimental Results

### 10.1 Standalone Training at Batch Size 128

| Metric | FP32 | AMP | Improvement |
|---|---:|---:|---:|
| Average Epoch Time | 6.25 s | 3.57 s | 1.75× faster |
| Total Training Time | 48.80 s | 32.39 s | 33.6% reduction |
| Test Accuracy | 63.97% | 66.45% | +2.48 percentage points |
| Peak GPU Memory | 4,958 MB | 2,159 MB | 56.45% reduction |

### 10.2 Complete Batch Size Comparison

| Batch Size | FP32 Epoch (s) | FP32 Total (s) | FP32 Memory (MB) | FP32 Accuracy | AMP Epoch (s) | AMP Total (s) | AMP Memory (MB) | AMP Accuracy | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 5.13 | 27.23 | 4955 | 75.39% | 6.05 | 32.78 | 2094 | 76.80% | 0.85× |
| 64 | 5.42 | 28.54 | 1017 | 73.69% | 3.88 | 20.66 | 769 | 72.14% | 1.40× |
| 128 | 5.84 | 29.85 | 1018 | 66.20% | 3.57 | 20.48 | 769 | 66.48% | 1.64× |
| 256 | 6.08 | 31.00 | 1511 | 65.14% | 3.62 | 19.58 | 769 | 60.85% | 1.68× |
| 512 | 6.06 | 33.23 | 4960 | 55.66% | 3.58 | 21.42 | 2098 | 51.27% | 1.69× |
| 1024 | 6.07 | 34.45 | 5264 | 66.92% | 3.58 | 21.97 | 2396 | 66.93% | 1.70× |
| 2048 | 6.08 | 34.72 | 10524 | 54.52% | 3.54 | 20.74 | 4783 | 54.83% | 1.72× |
| 4096 | 41.01 | 214.15 | 13254 | 56.34% | 3.54 | 24.99 | 9555 | 56.68% | 11.58× |

### 10.3 Peak GPU Memory Savings

| Batch Size | FP32 Memory | AMP Memory | Memory Saved |
|---:|---:|---:|---:|
| 32 | 4955 MB | 2094 MB | 57.74% |
| 64 | 1017 MB | 769 MB | 24.39% |
| 128 | 1018 MB | 769 MB | 24.46% |
| 256 | 1511 MB | 769 MB | 49.11% |
| 512 | 4960 MB | 2098 MB | 57.70% |
| 1024 | 5264 MB | 2396 MB | 54.48% |
| 2048 | 10524 MB | 4783 MB | 54.55% |
| 4096 | 13254 MB | 9555 MB | 27.91% |

### 10.4 Speedup Analysis

| Batch Size | Speedup |
|---:|---:|
| 32 | 0.85× |
| 64 | 1.40× |
| 128 | 1.64× |
| 256 | 1.68× |
| 512 | 1.69× |
| 1024 | 1.70× |
| 2048 | 1.72× |
| 4096 | 11.58× |

The results demonstrate that AMP provides the greatest performance benefit at batch size 4096, where FP32 experiences severe memory pressure.

---

## 11. Performance Visualizations

### 11.1 Original Comparison Chart

![Original Comparison](images/comparison.jpg)

### 11.2 Performance Comparison Dashboard

![Performance Dashboard](images/performance_comparison_dashboard.png)

### 11.3 AMP Speedup and Memory Savings

![AMP Speedup and Memory Savings](images/amp_speedup_and_memory_savings.png)

### 11.4 Batch Scaling Time and Memory

![Batch Scaling](images/batch_scaling_time_and_memory.png)

---

## 12. Discussion Questions

### Q1. Which provided a bigger benefit: mixed precision or increasing batch size?

Mixed precision delivered the larger performance benefit.

At batch size 2048, FP32 took 6.08 seconds per epoch, whereas AMP took 3.54 seconds, achieving 1.72× speedup.

At batch size 4096, AMP achieved 11.58× speedup because FP32 experienced severe memory pressure.

### Q2. Why did accuracy remain almost the same with FP16 computations?

AMP retains FP32 master weights and uses FP32 for numerically sensitive operations such as loss calculations and optimizer state.

This helps preserve numerical stability while allowing compute-intensive operations to benefit from FP16 acceleration.

### Q3. What is the purpose of GradScaler?

GradScaler scales the loss before backpropagation and unscales gradients before optimizer updates.

This helps prevent small FP16 gradients from underflowing to zero.

### Q4. Why does a small batch size use the GPU less efficiently?

Small batches expose less parallel work to the GPU and require more iterations per epoch.

Consequently, kernel launch and framework overhead can dominate execution.

At batch size 32, AMP took 6.05 seconds per epoch compared with 5.13 seconds for FP32.

### Q5. How can AMP reduce cloud GPU training costs?

AMP reduces total training time and memory requirements.

At batch size 2048:

- FP32 total training time: 34.72 seconds.
- AMP total training time: 20.74 seconds.

This represents approximately 40.3% less training runtime.

At batch size 4096, runtime decreases from 214.15 seconds to 24.99 seconds, an approximately 88.3% reduction.

---

## 13. Conclusion

This experiment successfully demonstrates the benefits of Automatic Mixed Precision for GPU-based deep learning.

The four-layer CNN was trained on CIFAR-10 using FP32 and AMP across eight batch sizes.

The results demonstrate:

1. AMP achieved 1.40×–1.72× speedup for batch sizes 64–2048.
2. AMP achieved 11.58× speedup at batch size 4096.
3. Peak GPU memory savings ranged from 24.39% to 57.74%.
4. AMP maintained comparable classification accuracy for larger batch sizes.
5. Gradient scaling improved numerical stability during FP16 training.
6. Mixed precision enabled more efficient GPU memory usage and Tensor Core acceleration.

The experiment highlights the importance of mixed precision techniques in modern deep learning applications.

---

## 14. Technologies Used

- Python
- PyTorch
- CUDA
- NVIDIA GeForce RTX 5060 Ti
- CIFAR-10 Dataset
- Automatic Mixed Precision
- FP32 and FP16
- torch.autocast
- torch.amp.GradScaler
- Adam Optimizer
- Matplotlib
- NumPy
- pandas
- Git
- GitHub

---

**Course:** Parallel and GPU Computing Lab

**Experiment Number:** 8

**Experiment Title:** Mixed Precision Model Training (FP32 vs AMP)

**Dataset:** CIFAR-10

**GPU:** NVIDIA GeForce RTX 5060 Ti

**Training Epochs:** 5

**Batch Sizes:** 32–4096

**Maximum Recorded Speedup:** 11.58×

**Maximum Peak Memory Savings:** 57.74%
