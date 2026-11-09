# CBA: Calibrate Before Align


## Requirements

Install a compatible CUDA-enabled version of PyTorch and torchvision, along with [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch). Then install the additional dependencies:

```bash
pip install -r requirements.txt
pip install ftfy regex tqdm
```

The repository includes a local `clip/` implementation. The requirements file is not a complete environment lockfile; use compatible versions of the external dependencies.


## Data and GPU Setup

Prepare the benchmark datasets and run all commands from the repository root. 
```bash
export DATA_ROOT=/path/to/datasets
export GPU=0
```


## Base-to-New Evaluation

```bash
bash scripts/b2n_all.sh
```

To run a single dataset and seed:

```bash
bash scripts/b2n_train.sh eurosat 1 16 0
bash scripts/b2n_test.sh eurosat 1 16 0 15
```


## Cross-Dataset and Domain Generalization

Train on ImageNet and evaluate cross-dataset transfer and domain generalization:

```bash
LOAD_EPOCH=4 bash scripts/xd_all.sh
```


```bash
XD_SEEDS="1 2 3" LOAD_EPOCH=4 bash scripts/xd_all.sh
```

For individual evaluations, the consolidated test script accepts `cd` (cross-dataset) or `dg` (domain generalization):

```bash
LOAD_EPOCH=4 bash scripts/xd_test.sh cd caltech101 1 0
LOAD_EPOCH=4 bash scripts/xd_test.sh dg imagenet_a 1 0
```

