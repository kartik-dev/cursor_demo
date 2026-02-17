# Using NVIDIA GPU in Cloudera Machine Learning (CML)

This folder contains Python examples for running GPU-accelerated deep learning in **Cloudera Machine Learning (CML)**.

## Prerequisites

1. **Cloudera Machine Learning** access (CDP console)
2. **GPU-enabled session** – When creating a session in CML, select a configuration with GPU (e.g., 4 cores / 8GB RAM / 1 GPU)

## Setup in CML

### 1. Create a GPU Session

- Go to your CML project
- Click **New Session** (or **Open Workbench**)
- Choose a **GPU runtime** (e.g., 1 GPU)
- Start the session

### 2. Install Dependencies

In a CML cell (Jupyter/IPython), run:

```python
# For PyTorch
%pip install torch torchvision scikit-learn pandas matplotlib

# OR for TensorFlow
%pip install tensorflow scikit-learn pandas matplotlib
```

Or use the requirements file:

```bash
pip install -r requirements_cloudera_gpu.txt
```

### 3. Verify GPU

**PyTorch:**
```python
import torch
print(torch.cuda.is_available())  # Should print True
print(torch.cuda.get_device_name(0))
```

**TensorFlow:**
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

## Scripts

| File | Framework | Description |
|------|-----------|-------------|
| `cloudera_gpu_pytorch.py` | PyTorch | Fashion MNIST CNN training with explicit GPU usage |
| `cloudera_gpu_tensorflow.py` | TensorFlow | Fashion MNIST CNN – TensorFlow uses GPU automatically |

## Run

```bash
# PyTorch
python cloudera_gpu_pytorch.py

# TensorFlow
python cloudera_gpu_tensorflow.py
```

## Key Points

- **CML** provides GPU runtimes with NVIDIA drivers and CUDA pre-installed
- **PyTorch**: Move tensors and model to GPU with `.to(device)` where `device = torch.device("cuda:0")`
- **TensorFlow**: Uses GPU by default when available; no extra code needed
- Use `nvidia-smi -l` in a terminal to monitor GPU usage during training

## References

- [Deep Learning with NVIDIA GPUs in CML](https://cloudera.com/blog/technical/deep-learning-with-nvidia-gpus-in-cloudera-machine-learning.html)
- [NVIDIA RAPIDS in Cloudera Machine Learning](https://cloudera.com/blog/technical/nvidia-rapids-in-cloudera-machine-learning.html)
