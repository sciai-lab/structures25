<div align="center">

# STRUCTURES25

[![paper](https://img.shields.io/badge/-JACS_2025-25317b?logo=doi&logoColor=white)](https://doi.org/10.1021/jacs.5c06219)
[![pypi](https://img.shields.io/pypi/v/mldft?label=PyPI&labelColor=ffd242&logo=pypi&logoColor=black&color=ffd242)](https://pypi.org/project/mldft/)
[![python](https://img.shields.io/badge/-Python_3.11--3.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/-PyTorch_2.4-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.5-792ee5?logo=lightning&logoColor=white)](https://lightning.ai/docs/pytorch/stable/)
[![hydra](https://img.shields.io/badge/-Hydra_1.3-006577?logo=data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAMAAABF0y%2BmAAAAIGNIUk0AAHomAACAhAAA%2BgAAAIDoAAB1MAAA6mAAADqYAAAXcJy6UTwAAAB7UExURQAAABNwgxRwgTGBlARneniqsz2Jl4S0vWmfqrHO1AprfQ5tgMzg5Nzq7SZ8jxl0iEKNo1qbtGejvFOWqxl0hPz9%2Fcfd4WymwDWEmXSrwpa%2Fx%2B309kuSqCV7kECLmht0iBZyhYyzwQVneSl%2Bkxp0iD2KoF%2Bet4yrscbR0zfIr%2BcAAAABdFJOUwBA5thmAAAAAWJLR0QAiAUdSAAAAAd0SU1FB%2BoICQ46C46WvPQAAAFBSURBVCjPhdLbeoMgDABgKXWeqoVklqzDqVAP7%2F%2BEk3qgdBfLFfp%2FSUg0iv4LdvJnfn7D%2BMOfkzS0UxZHUc4YKxxeigCLS1ldhQSJomJJ%2BRngOatvCMoFICEL66Z1XX6pNYDekN2%2Fs%2BW9FAJAI51CJJcH%2BpZpfS%2BxCbAC11HGdQ2U1Qnlr9g8u%2BHPvY7bLut10JU%2FUZruFpNJJNhXpPWe1sQaiFDJxx9UkgSotf3V47CNCGoPWYUoNUrl9agsNvSZSultFWe91hx85jjIbsV8Qd1YPAiJjODb98Rl3URerbEWNywcpoR2LzsYrqB6wYmjaLdcEPK4ULFk0IS07E%2FvF8Z9lAIc9lZyY6ybB0Zx7J4tz8OUCRobw5uu4RU7PlrRLiimGVoNI%2Fi9rZNYh%2FHctw%2FSTf6GfNBKpHNvozz8Z38BX7cmFbu2T9kAAAAASUVORK5CYII%3D)](https://hydra.cc/)
[![pre-commit](https://img.shields.io/badge/-pre--commit-fab040?logo=precommit&logoColor=white)](https://github.com/sciai-lab/structures25/blob/main/.pre-commit-config.yaml)

</div>

![figure1](https://github.com/user-attachments/assets/00abb696-95e3-4aaa-857b-2b7548d45646)

This repository contains the code used in our publication [Stable and Accurate Orbital-Free Density Functional Theory Powered by Machine Learning](https://pubs.acs.org/doi/10.1021/jacs.5c06219). Using equivariant graph neural networks, we enable Orbital-Free Density Functional Theory calculations by learning the kinetic energy functional from data.

## Quickstart

### Inference only (using PyPI)

Installation:

```bash
pip install mldft \
torch-scatter torch-sparse torch-cluster --find-links https://data.pyg.org/whl/torch-2.4.1+cu124.html \
git+https://github.com/sciai-lab/tensor_frames.git@cd1addfd3c82a47095c9961ab999dcabfab4c21d
```

Use our setup script to download models and set environment variables:

```bash
mldft_setup
```

Run inference on xyz files using our model either trained on QM9 (`str25_qm9`) or QMUGS (`str25_qmugs`):

```bash
mldft example.xyz --model str25_qm9
```

### Full Research Workflow

Installation using uv:

```bash
git clone https://github.com/sciai-lab/structures25.git
cd structures25
uv sync
```

For installation instructions without uv or cpu support visit the [Installation Guide](https://sciai-lab.github.io/structures25/installation.html). If you have built the docs locally, open `docs/build/html/installation.html`.
Now you can either go to the replication guide [REPLICATION_GUIDE.md](REPLICATION_GUIDE.md) to reproduce results from our paper or see the usage below.

## Usage

The full usage manual now lives in our documentation. Visit the [Usage Guide](https://sciai-lab.github.io/structures25/usage.html) for detailed instructions on data generation, training, and density optimization workflows. To reproduce the results from our paper, continue to use [REPLICATION_GUIDE.md](REPLICATION_GUIDE.md). After building the docs locally, you can open `docs/build/html/usage.html`.

## Additional information

#### Build documentation

```bash
make docs
# or to build from scratch:
make docs-clean
```

#### Template

For more details about the template, visit: https://github.com/ashleve/lightning-hydra-template

## Third-party licenses

This code adapts code from the following third party libraries:

- [pytorch_geometric](https://github.com/pyg-team/pytorch_geometric)
- [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template)

These are distributed under the

<details>
  <summary>MIT License</summary>
  <p>
    Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

</p>
</details>

## Citation

If you use this repository in your research, please cite the following paper:

```
@article{Remme_Stable_and_Accurate_2025,
    author = {Remme, Roman and Kaczun, Tobias and Ebert, Tim and Gehrig, Christof A. and Geng, Dominik and Gerhartz, Gerrit and Ickler, Marc K. and Klockow, Manuel V. and Lippmann, Peter and Schmidt, Johannes S. and Wagner, Simon and Dreuw, Andreas and Hamprecht, Fred A.},
    doi = {10.1021/jacs.5c06219},
    journal = {Journal of the American Chemical Society},
    number = {32},
    pages = {28851--28859},
    title = {{Stable and Accurate Orbital-Free Density Functional Theory Powered by Machine Learning}},
    url = {https://doi.org/10.1021/jacs.5c06219},
    volume = {147},
    year = {2025}
}
```
