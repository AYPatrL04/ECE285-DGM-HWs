# WikiArt GAN

## Environment setup

Tested with Python 3.12, PyTorch 2.13.0, TorchVision 0.28.0, and CUDA 13.2 on Linux
with an NVIDIA RTX 5080.

```bash
conda create -n vae python=3.12 -y
conda activate vae
python -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install numpy pillow matplotlib pytorch-ignite==0.5.5 scipy jupyterlab ipykernel
python -m ipykernel install --user --name vae --display-name "Python (vae)"
jupyter lab
```

For other platforms, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

Select the `Python (vae)` kernel. Download and extract WikiArt, then set `data_dir`
in the dataset cell to the directory containing its image folders. The default
path is relative to the notebook:

```python
data_dir = Path("archive")
```

Images can be grouped by painting style under this directory or under a nested
`wikiart/` directory. Labels are ignored. The notebook reads an existing
`cache/wikiart_64_rgb_uint8.pt` if available; otherwise it preprocesses the images
into RAM without writing a new cache.

Run the notebook from top to bottom. The first FID/IS evaluation downloads the
ImageNet-pretrained Inception-v3 weights to the standard PyTorch cache.

## Notebooks

The notebook is independent and follows model definition, dataset loading,
training, and output. Training uses 64 × 64 RGB images normalized to [-1, 1],
100 latent dimensions, batch size 128, 50 epochs, seed 42, and BF16 on CUDA.
Both networks use Adam with learning rate 0.0002 and betas (0.5, 0.999), with one
D update and one G update per batch. Parameters and BCE losses remain FP32.

| Notebook | Implementation |
|---|---|
| [DCGAN.ipynb](DCGAN.ipynb) | Residual generator with nearest-neighbor upsampling and 3 × 3 convolutions; DCGAN-style discriminator with BatchNorm; non-saturating BCE loss and EMA sampling. |

Every five epochs, CPU copies of raw G, EMA G, and D weights are kept in the
`records` list. EMA decay is 0.999, and its BatchNorm statistics are recalibrated
using 2,048 fixed Gaussian inputs before each snapshot. Evaluation uses FP32.
Training history, snapshots, metrics, and sample grids stay in memory. Each run
displays epoch logs, loss/FID curves, checkpoint sample grids, and six final
samples inline, without exporting result files or model checkpoints.
The committed notebook includes the completed run outputs. Restarting the
kernel discards the model weights and lists; saved notebook outputs remain visible.

## Model comparison and selection

We selected residual G with BatchNorm D and BCE after preliminary comparisons.
With EMA, residual G reduced the mean validation FID across seeds 42 and 43 from
51.03 for the original DCGAN to 44.60. The tested spectral-normalized D variants
with BCE or hinge loss performed worse under the same training budget. The
committed notebook runs the selected architecture; the results below are from
its latest 50-epoch run, rather than those preliminary comparisons.

Of 81,444 images, 69,204 are used for training, 4,096 for validation, and 8,144 for
testing. The test split uses seed 42; validation is reserved from the remaining
training images using seed 31415. Each snapshot is evaluated against the same
4,096 validation images and 4,096 generated images using sampling seed 2026.

| Epoch | Raw G FID ↓ | EMA G FID ↓ | EMA G IS ↑ |
|---|---:|---:|---:|
| 5 | 117.77 | 197.79 | 2.045 |
| 10 | 89.76 | 130.73 | 3.946 |
| 15 | 90.45 | 101.63 | 4.799 |
| 20 | 79.35 | 79.83 | 5.108 |
| 25 | 64.45 | 68.90 | 5.393 |
| 30 | 54.09 | 56.28 | 5.489 |
| 35 | 53.47 | 49.58 | 5.604 |
| 40 | 47.12 | 46.86 | 5.484 |
| **45** | 55.51 | **45.59** | **5.923** |
| 50 | 52.60 | 46.72 | 5.820 |

The report uses **EMA G at epoch 45**, selected by the lowest validation FID.
Epoch 50 has a higher validation FID, so the final epoch is not automatically
used. The test set is evaluated only after this selection is fixed.

| Split | Real / generated images | FID ↓ | IS ↑ |
|---|---:|---:|---:|
| Validation | 4,096 / 4,096 | 45.59 | 5.923 |
| Test | 8,144 / 8,144 | **39.22** | **5.689** |

Test sampling uses seed 44; the six displayed samples use seed 43. FID and IS
use PyTorch-Ignite with ImageNet-pretrained TorchVision Inception-v3: 2,048 pooled
features for FID and 1,000-class probabilities for IS. Images are mapped to
[0, 1], resized to 299 × 299 with bilinear antialiasing, and normalized with
ImageNet mean and standard deviation. Validation and test FIDs use different
image sets and counts, so they should not be compared as a measure of improvement.

Samples show portrait-like figures, landscape textures, and varied color
palettes, while facial features, boundaries, and fine details remain distorted.
