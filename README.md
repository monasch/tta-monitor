# Monitoring Risks in TTA
Code for paper Monitoring Risks in Test-Time Adaptation.


## Setup 
1. Clone or download this repo. `cd` yourself to it's root directory.
2. Create and activate python [conda](https://www.anaconda.com/) enviromnent: `conda env create -f environment.yml`
3. Activate conda environment:  `conda activate risk-tta`


## Code
- For main experiment pipeline (TTA with risk monitoring), see: `main.sh`
    - To run ImageNet TENT experiment, do the following first:
        - Download the [ImageNet dataset](https://www.image-net.org) and update `DATA_DIR` field (or use the path to the locally saved version)
        - Download the [pretrained ViT model](https://drive.google.com/drive/folders/1mTD-sVCBi-lBcfbcruZ5CBlFtgV441rR?usp=sharing) and update `CKPT_DIR` field
- To visualize the results, see: `exp_plot.ipynb`

In case of issues with the code, open a github issue (preferred). You can also reach out to m.c.schirmer@uva.nl or m.jazbec@uva.nl .

## Acknowledgements
The [Robert Bosch GmbH](https://www.bosch.com) is acknowledged for financial support. 
