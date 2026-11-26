# Brain Tumor MRI Classification with DenseNet121

Fine-tuning a pretrained DenseNet121 (PyTorch) to classify brain MRI scans, and testing how the **activation function** and the **amount of data augmentation** change the result.

## What it does

- Loads the public [Brain Tumor MRI dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (~7,200 images) with `kagglehub`.
- Fine-tunes an ImageNet-pretrained DenseNet121 (Adam, lr = 1e-4, 30 epochs, batch size 32).
- Swaps every ReLU in the network for GELU or SiLU with a small recursive function, so the same model can be tested with different activations.
- Runs 3 augmentation levels (light, standard, strong) × 3 activations = **9 full training runs**.
- Uses **Grad-CAM** to show which regions of each scan the model looked at.

## Results (test set)

| Augmentation | ReLU | GELU | SiLU |
|---|---|---|---|
| Light | 95.06% | 94.75% | 93.63% |
| Standard | 95.19% | 95.06% | 93.37% |
| **Strong** | **95.50%** (F1 0.954) | 95.19% | 93.69% |

- Best: strong augmentation + ReLU.
- More augmentation helped every activation a little.
- SiLU was the weakest in every setting.

## What broke / what I learned

- **SiLU underperformed every time.** I expected the "smoother" activations to win. They didn't, because the network was pretrained with ReLU, and swapping the activation changes features the pretrained weights were tuned for.
- **Each run takes about 30 minutes on a Colab GPU**, so 9 runs meant planning the experiment grid up front instead of tweaking one setting at a time.

## Files

- `brain_tumor_densenet121.ipynb`: full code with training logs, plots and Grad-CAM outputs
- `paper.pdf`: write-up with related work and discussion

## Run it

Open the notebook in Google Colab with a GPU runtime and run all cells. It downloads the dataset automatically.

Requirements: `torch`, `torchvision`, `kagglehub`, `scikit-learn`, `pandas`, `matplotlib`, `grad-cam`
