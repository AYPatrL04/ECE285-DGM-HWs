# Histopathology DDPM

## Environment setup

Install `torch` and `torchvision` in your Python environment using the
[PyTorch installation selector](https://pytorch.org/get-started/locally/).
Choose a CUDA build for GPU training.

```bash
python -m pip install numpy pillow matplotlib scipy pytorch-ignite jupyterlab ipykernel
jupyter lab
```

Select the kernel for this environment.

## Dataset and execution

Extract the homework dataset so the Histopathology PNGs are under
`archive/data/Histopathology/`, relative to [DDPM.ipynb](DDPM.ipynb).
You can change `data_dir` in the dataset cell to use another location.

Run the notebook from top to bottom. It performs one training run and displays
loss curves, generated images, and test FID/IS inline. The first evaluation
downloads the ImageNet-pretrained Inception-v3 weights.
