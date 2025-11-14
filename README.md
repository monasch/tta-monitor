# Monitoring Risks in Test-Time Adaptation

This repository contains the code for the paper [Monitoring Risks in Test-Time Adaptation](https://arxiv.org/abs/2507.08721) published at NeurIPS 2025.
>Mona Schirmer, Metod Jazbec, Christian Naesseth and Eric Nalisnick. Monitoring Risks in Test-time Adaptation. Advances in Neural Information Processing Systems, 39, 2025.
<p align="center">
  <img width="600" src="thumbnail.png">
</p>

## Prerequisites
To set up a [conda](https://www.anaconda.com/) environment with the required packages, run
```
conda env create -f environment.yml
conda activate risk-tta
```


## Running TTA-Monitor
To monitor the expected classification error (0–1 loss) using uncertainty as a loss proxy, run:
```
python monitor.py --cfg cfgs/{dataset}/{tta-method}.yaml MONITORING.ERROR_DIST expectation MONITORING.E 0_1_loss MONITORING.E_HAT max_class_prob
```

To monitor the probability of high Brier loss, run:
```
python monitor.py --cfg cfgs/{dataset}/{tta-method}.yaml MONITORING.ERROR_DIST quantile MONITORING.E brier_score MONITORING.E_HAT max_class_prob
```
Please see `main.sh` for complete configurations of the main experiment pipeline.


### Supported Loss Proxies
The following loss proxies (```MONITORING.E_HAT```) are supported:
- ```max_class_prob``` : Uncertainty (default)
- ```energy``` : Energy score as in Appendix A.2
- ```entropy``` : Entropy as in Appendix A.2
- ```min_proto_dist``` : Distance to the closest prototype for last-layer TTA methods as in Section 5.4

To test a new loss proxy, add it to ```evaluate.py``` and ```calibration.py```. 


### Example: Monitoring TENT on ImageNet-C
To run the ImageNet-C experiment with TENT (Figure 2), do the following:
1. Download the [ImageNet dataset](https://www.image-net.org) 
2. Download the [pretrained ViT model](https://drive.google.com/drive/folders/1mTD-sVCBi-lBcfbcruZ5CBlFtgV441rR?usp=sharing) 
3. Update `main.sh` with your `DATA_DIR` and `CKPT_DIR` and execute. 
4. To visualize the results, see: `exp_plot.ipynb`

The repository also contains helper functions for other datasets such as `Yearbook` and `FMoW-Time` (see `lib/load_datasets.py`). Supported TTA methods are `TENT`, `SHOT`, `SAR`, `CoTTA`, `T3A` and `STAD` (see `lib/methods`).


## Correspondence
In case of issues with the code, open a github issue. You can also reach out to m.c.schirmer@uva.nl or m.jazbec@uva.nl.


## Acknowledgements
The code is based on the original [CoTTA](https://github.com/qinenergy/cotta) code base. It uses data elements, models and checkpoints from [Wild-Time](https://github.com/huaxiuyao/Wild-Time), [RobustBench](https://github.com/RobustBench/robustbench) and [DomainBed](https://github.com/facebookresearch/DomainBed). Confidence sequences are computed using [confseq package](https://github.com/gostevehoward/confseq).

The [Robert Bosch GmbH](https://www.bosch.com) is acknowledged for financial support. 


## Citation 
If you find this work useful, consider citing:
```
@article{schirmer2025monitoring,
  title={Monitoring risks in test-time adaptation},
  author={Schirmer, Mona and Jazbec, Metod and Naesseth, Christian A and Nalisnick, Eric},
  journal={Advances in Neural Information Processing Systems},
  volume={39},
  year={2025}
```











