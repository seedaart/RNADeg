# Project Overview
This repoistory contains the following three folders:
1. `baselines`: includes the code for the `XGBoost` and `RNADegformer` baseline models
2. `notebooks:`: contains all the source code for preprocessing data, implementing the continuous model, adding the FSQ bottleneck
3. `checkpoints`: includes checkpoint files for the models


# Dependencies to Install
1. For data preprocessing:
```
pip install arnie
conda install -y -c conda-forge -c bioconda viennarna
```
Other dependencies are as follows:
```
pandas
numpy
matplotlib.pyplot
torch
```

# Data
- [Open Vaccine](https://drive.google.com/drive/folders/1qvydKhz5U19v6XOUlbwya27v2SJLgVia?usp=sharing)
- [Ribonanza](https://drive.google.com/drive/folders/1-f85S7UvNsfD229AdRgR50o23SdV7tFQ?usp=sharing)
  - [BPP Files](https://drive.google.com/drive/folders/1tnnAXf5-wznpVOP8yawmM2laqpWRuTkQ?usp=sharing) 
