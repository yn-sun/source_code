# Neural Architecture Generation via Contrastive Representation Learning
This is the main code of NAGCRL.
## Setup
### Installing packages
First create a conda enviroment
```python
conda create -n nagcrl python=3.9
conda activate nagcrl
```
Install conda packages
```python
pip install -r requirements.txt
```
### Downloading Datastes
Two datasets are required:
* [ImageNet](https://www.image-net.org/download.php)
* [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

Two search spaces need to installed follow the instructions:
* [NAS-Bench-201](https://github.com/D-X-Y/NAS-Bench-201).
* [AutoFormer](https://github.com/microsoft/Cream/tree/main/AutoFormer)

## Experiments
Training architectures to obtain zero-cost label
```python
python score_networks.py
```
Training architectures to obtain contrastive representation
```python
python contrastive.py
```
Constructing diffusion model
```python
cd Diffusion
python train.py
```
Generating architectures by diffusion model
```python
python sample_diffusion.py
```