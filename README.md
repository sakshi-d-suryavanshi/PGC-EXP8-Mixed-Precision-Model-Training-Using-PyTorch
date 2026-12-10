# Experiment 8: Mixed Precision Model Training Using PyTorch

## 1. Aim

To implement and compare Full Precision (FP32) and Automatic Mixed Precision (AMP) training using PyTorch and CUDA.

The experiment studies how mixed precision affects:
- Model training time.
- GPU memory consumption.
- Model accuracy.
- Performance at different batch sizes.

## 2. Objectives

1. Understand FP32 and FP16 floating-point precision.
2. Implement CNN model training using FP32.
3. Implement Automatic Mixed Precision (AMP).
4. Understand PyTorch autocast and GradScaler.
5. Compare training performance using different batch sizes.
6. Measure GPU memory consumption and training time.
7. Generate comparison graphs for FP32 and AMP.

## 3. Hardware Specifications

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 4500 Ada Generation |
| GPU Memory | 24 GB |
| Compute Capability | 8.9 |
| Tensor Core Support | Yes |
| GPU Architecture | NVIDIA Ada Lovelace |

## 4. Software Requirements

| Software | Version |
|---|---|
| Operating System | Windows 11 with WSL2 Ubuntu |
| Python | 3.12.16 |
| PyTorch | 2.15.0+cu132 |
| Torchvision | 0.29.2+cu132 |
| Matplotlib | 3.11.2 |
| Pandas | 3.1.2 |
| CUDA Driver Support | CUDA 13.2 reported by NVIDIA driver |
| CUDA Toolkit (nvcc) | 12.4.131 |

## 5. Dataset

**Dataset Used: MNIST**

The experiment uses the MNIST handwritten digit dataset.

| Property | Value |
|---|---|
| Training Images | 60,000 |
| Testing Images | 10,000 |
| Image Size | 28 × 28 |
| Number of Classes | 10 |
| Input Channels | 1 |
| Image Type | Grayscale |

MNIST was selected because downloading CIFAR-10 was taking too long. The lab manual permits MNIST as an alternative dataset.

## 6. CNN Model Architecture

A Convolutional Neural Network (CNN) is used for handwritten digit classification.

The model contains:

1. Convolutional layer with 64 filters.
2. Batch Normalization and ReLU activation.
3. Convolutional layer with 128 filters.
4. Batch Normalization and ReLU activation.
5. Max Pooling.
6. Convolutional layer with 256 filters.
7. Batch Normalization and ReLU activation.
8. Convolutional layer with 256 filters.
9. Batch Normalization and ReLU activation.
10. Max Pooling.
11. Adaptive Average Pooling.
12. Fully Connected Classification Layer.

The model classifies input images into 10 digit classes (0–9).

## 7. Concepts Used

### FP32 (Full Precision)

- Uses 32-bit floating-point numbers.
- Provides higher numerical precision.
- Generally requires more memory.
- Used as the baseline for comparison.

### FP16 (Half Precision)

- Uses 16-bit floating-point numbers.
- Requires less memory than FP32 for each value.
- Can improve computation speed on supported GPUs.
- Has a smaller numerical range and precision.

### AMP (Automatic Mixed Precision)

AMP automatically selects suitable numerical precision for different operations.

- Model weights remain in FP32.
- Suitable operations use FP16.
- Autocast automatically selects the precision.
- GradScaler helps prevent gradient underflow during FP16 training.

**Important:** AMP is mixed-precision training, not pure FP16 training.

## 8. Project Structure

```text
Experiment_7/
│
├── data/
│
├── results/
│   ├── comparison_accuracy.png
│   ├── comparison_memory.png
│   ├── comparison_speedup.png
│   └── comparison_time.png
│
├── lab_common.py
├── step0_check.py
├── step2_fp32.py
├── step3_amp.py
├── step3_see_autocast.py
├── step4_batch_sweep.py
├── step5_compare.py
│
├── results.csv
│
└── README.md
```

## 9. Implementation Steps

### Step 1: Environment Verification

Verified PyTorch, CUDA availability, GPU name, compute capability, and GPU memory.

Command:

```bash
python step0_check.py
```

Output:

```text
PyTorch version : 2.15.0+cu132
CUDA available : True
GPU name : NVIDIA RTX 4500 Ada Generation
Compute capability : 8.9
GPU memory (GB) : 24.0
Tensor Cores : Supported on this GPU architecture
```

### Step 2: Dataset Loading and Common Model

Implemented the common Python file `lab_common.py`.

It performs:
- MNIST dataset loading.
- Data preprocessing and normalization.
- CNN model creation.
- Training and testing.
- Training time measurement.
- GPU memory measurement.
- Result storage in CSV format.

Training configuration:

| Parameter | Value |
|---|---|
| Dataset | MNIST |
| Epochs | 5 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Cross Entropy |
| Initial Batch Size | 128 |

### Step 3: FP32 Training

Implemented baseline training using full precision.

Command:

```bash
python step2_fp32.py
```

Recorded result:

| Metric | FP32 |
|---|---:|
| Batch Size | 128 |
| Epochs | 5 |
| Average Epoch Time | 3.52 seconds |
| Total Training Time | 19.34 seconds |
| Final Accuracy | 97.32% |
| Peak GPU Memory | 2609 MB |

### Step 4: AMP Training

Implemented Automatic Mixed Precision using PyTorch autocast and GradScaler.

Command:

```bash
python step3_amp.py
```

Recorded result:

| Metric | AMP |
|---|---:|
| Batch Size | 128 |
| Epochs | 5 |
| Average Epoch Time | 1.78 seconds |
| Total Training Time | 9.73 seconds |
| Final Accuracy | 98.35% |
| Peak GPU Memory | 879 MB |

### Step 5: Autocast Verification

Command:

```bash
python step3_see_autocast.py
```

Output:

```text
Weights are stored in : torch.float32
Output is computed in : torch.float16
```

This confirms that model weights remain FP32 while the tested model output is computed in FP16 under autocast.

### Step 6: Batch-Size Experiments

Tested different batch sizes to understand their effect on training performance.

Batch sizes:

```text
32, 64, 128, 256, 512, 1024, 2048, 4096, 8192
```

Both FP32 and AMP were tested for all nine batch sizes.

Each experiment was performed for five epochs.

Command:

```bash
python step4_batch_sweep.py
```

All tested configurations completed successfully without an out-of-memory error.

### Step 7: Result Storage

All training results were stored in:

```text
results.csv
```

The CSV contains:
- Training mode.
- Batch size.
- Number of epochs.
- Average epoch time.
- Total training time.
- Final test accuracy.
- Peak allocated GPU memory.

### Step 8: Comparison Graphs

Implemented `step5_compare.py` to generate four comparison graphs.

Command:

```bash
python step5_compare.py
```

Generated graphs:

1. `comparison_time.png` – FP32 vs AMP training time.
2. `comparison_memory.png` – FP32 vs AMP GPU memory.
3. `comparison_accuracy.png` – FP32 vs AMP accuracy.
4. `comparison_speedup.png` – AMP speed-up compared with FP32.

All graphs are saved inside the `results/` directory.

## 10. Experimental Results

### Table 1: Hardware and Software Configuration

| Parameter | Value |
|---|---|
| GPU | NVIDIA RTX 4500 Ada Generation |
| GPU Memory | 24 GB |
| Compute Capability | 8.9 |
| Tensor Cores | Supported |
| PyTorch | 2.15.0+cu132 |
| Dataset | MNIST |
| Epochs | 5 |

### Table 2: FP32 vs AMP Baseline Comparison

Initial baseline experiments at batch size 128:

| Metric | FP32 | AMP |
|---|---:|---:|
| Average Epoch Time | 3.52 s | 1.78 s |
| Total Training Time | 19.34 s | 9.73 s |
| Final Accuracy | 97.32% | 98.35% |
| Peak GPU Memory | 2609 MB | 879 MB |

### Table 3: Batch-Size Performance Comparison

The following table uses the batch-sweep results, including the latest batch-size 128 run.

| Batch Size | FP32 Time (s) | AMP Time (s) | FP32 Accuracy | AMP Accuracy |
|---:|---:|---:|---:|---:|
| 32 | 3.27 | 4.23 | 98.03% | 97.51% |
| 64 | 3.03 | 2.61 | 96.27% | 93.72% |
| 128 | 3.51 | 1.86 | 96.76% | 97.82% |
| 256 | 3.94 | 1.72 | 98.44% | 96.16% |
| 512 | 4.18 | 1.77 | 97.04% | 97.76% |
| 1024 | 4.28 | 1.85 | 98.41% | 98.49% |
| 2048 | 4.27 | 1.88 | 97.57% | 97.32% |
| 4096 | 4.32 | 1.91 | 97.07% | 97.14% |
| 8192 | 36.63 | 1.94 | 64.78% | 66.31% |

*Time represents average training time per epoch.*

### Table 4: GPU Memory Comparison

| Batch Size | FP32 Memory (MB) | AMP Memory (MB) |
|---:|---:|---:|
| 32 | 2609 | 880 |
| 64 | 784 | 449 |
| 128 | 832 | 490 |
| 256 | 1381 | 1142 |
| 512 | 2609 | 2000 |
| 1024 | 4665 | 3711 |
| 2048 | 9049 | 7142 |
| 4096 | 17817 | 14002 |
| 8192 | 22035 | 16903 |

*Memory values are the measured peak allocated memory recorded by the experiment.*

### Table 5: Speed-up Comparison

Speed-up is calculated using:

```text
Speed-up = FP32 Average Epoch Time / AMP Average Epoch Time
```

| Batch Size | Speed-up |
|---:|---:|
| 32 | 0.77× |
| 64 | 1.16× |
| 128 | 1.89× |
| 256 | 2.29× |
| 512 | 2.36× |
| 1024 | 2.31× |
| 2048 | 2.27× |
| 4096 | 2.26× |
| 8192 | 18.88× |

## 11. Performance Analysis

### Training Time

AMP generally achieved lower training time than FP32.

At batch size 128:
- FP32 average epoch time: 3.51 seconds.
- AMP average epoch time: 1.86 seconds.
- AMP achieved approximately 1.89× speed-up.

At batch size 8192:
- FP32 average epoch time: 36.63 seconds.
- AMP average epoch time: 1.94 seconds.
- AMP achieved approximately 18.88× speed-up.

### GPU Memory

AMP consumed less measured peak allocated GPU memory than FP32 at every tested batch size.

At batch size 8192:
- FP32: 22035 MB.
- AMP: 16903 MB.

AMP reduced measured peak memory by approximately 23.3%.

### Model Accuracy

The highest recorded accuracy in the batch-size sweep was 98.49% using AMP at batch size 1024.

However, AMP did not always produce higher accuracy than FP32.

At batch size 8192, both methods achieved relatively low accuracy after five epochs. This demonstrates that increasing batch size does not automatically improve model accuracy.

## 12. Discussion

### 1. What is the difference between FP32 and FP16?

FP32 uses 32-bit floating-point values and provides higher numerical precision. FP16 uses 16-bit floating-point values and requires less memory. FP16 can improve computation speed on supported GPUs.

### 2. What is Automatic Mixed Precision?

AMP automatically uses different numerical precisions during model training. It uses FP16 for suitable operations and keeps model weights in FP32 to maintain numerical stability.

### 3. Why is GradScaler used?

GradScaler scales the loss during FP16 training to help prevent small gradients from becoming zero due to limited numerical precision. It also manages gradient unscaling before optimizer updates.

### 4. Why does AMP reduce GPU memory usage?

FP16 operations use fewer bits than FP32 operations. This reduces memory requirements for suitable intermediate computations and can improve GPU performance.

### 5. Does AMP always improve accuracy and speed?

No. AMP does not guarantee higher accuracy or faster training in every situation. Performance depends on the GPU, model architecture, batch size, and workload.

## 13. Applications in Industry

Mixed precision training is useful in:

1. **Deep Learning:** Speeds up training of large neural networks.
2. **Computer Vision:** Used in image classification and object detection.
3. **Natural Language Processing:** Helps train transformer-based models.
4. **Medical Imaging:** Supports efficient training of medical image analysis models.
5. **Generative AI:** Helps improve training efficiency for large AI models.
6. **Cloud Computing:** Reduces GPU memory requirements and can improve hardware utilization.

## 14. Conclusion

In this experiment, FP32 and Automatic Mixed Precision training were implemented and compared using PyTorch on an NVIDIA RTX 4500 Ada GPU.

AMP generally achieved faster training and lower measured GPU memory consumption than FP32. The experiments also showed that batch size affects training time, memory usage, and accuracy.

The results demonstrate that Automatic Mixed Precision is an effective technique for improving deep learning training efficiency on compatible GPUs.

## 15. How to Run the Project

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Verify the GPU:

```bash
python step0_check.py
```

Run FP32 training:

```bash
python step2_fp32.py
```

Run AMP training:

```bash
python step3_amp.py
```

Verify autocast:

```bash
python step3_see_autocast.py
```

Run batch-size experiments:

```bash
python step4_batch_sweep.py
```

Generate comparison graphs:

```bash
python step5_compare.py
```

View the results:

```bash
cat results.csv
```

View generated graphs:

```bash
ls -lh results/
```

## 16. Final Project Outcome

- Successfully implemented FP32 training.
- Successfully implemented AMP training.
- Verified FP32 weights and FP16 autocast output.
- Tested nine batch sizes for both training modes.
- Completed 18 unique batch-size configurations.
- Recorded training time, accuracy, and GPU memory usage.
- Generated four comparison graphs.
- Stored experimental results in CSV format.

**Final Outcome:** AMP demonstrated improved training efficiency and lower measured GPU memory usage across the tested batch sizes on the NVIDIA RTX 4500 Ada GPU.
