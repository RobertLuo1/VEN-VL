# <img src="assets/ven_icon.png" width="42" align="center"> VEN-VL: A Visual Ensemble MoE Framework for Effective and Efficient Multi-Modal Understanding

[Yinghao Wu*](https://scholar.google.com/citations?user=lg9s6u8AAAAJ&hl=en),[Zhuoyan Luo*](https://robertluo1.github.io/), [Yiyao Yu](https://scholar.google.com/citations?user=RxIMGGIAAAAJ&hl=zh-CN), [Zhaojian Yu](https://scholar.google.com/citations?user=bYO75EEAAAAJ&hl=zh-CN), [Yujiu Yang](https://scholar.google.com.hk/citations?user=4gH3sxsAAAAJ&hl=th), [Xiao-Ping Zhang](https://sites.google.com/view/xiaopingzhang/home)

Tsinghua University

<a href='https://arxiv.org/pdf/2605.25952'><img src='https://img.shields.io/badge/ArXiv-2605.25952-red'></a>

## 🔥 Updates
- [2026/08/24] 🔥🔥🔥 VEN-VL is accepted by EMNLP 2026
- [2026/05/25] The code is coming soon.

## 📖 Abstract
Despite the remarkable progress achieved by recent efficient methods in accelerating multimodal understanding, they still suffer from noticeable performance degradation.
Their emphasis on the high compression ratio of a single visual clue and reliance on the heuristic pruning strategy with coarse attention alignment incurs a bottleneck on the information *capacity* and *density* of visual tokens. 
Addressing this limitation, we propose VEN-VL, a visual ensemble MoE framework for effective and efficient perception following the *enrich then compact* principle. Specifically, we first enrich the information capacity by unifying the visual representations of different perspectives, and then progressively compact it with adaptive routers in specialized visual experts to enhance the information density. Furthermore, we incorporate the reconstruction ability of vanilla structure via explicit visual supervision, facilitating crucial information preservation. 
Experimental results demonstrate our superiority in complex visual tasks with few information-condensed tokens, which effectively bridges the gap between performance and efficiency. 
<p align="center">
<img src="assets/teaser.png" width="80%"/>
</p>

## 📗 FrameWork
<p align="center">
<img src="assets/framework.png" width="100%"/>
</p>


## ❤️ Acknowledgement
Code in this repository is built upon several public repositories. Thanks for the wonderful work [LLaVA](https://github.com/haotian-liu/llava)! !

## ⭐️ BibTeX
if you find it helpful, please cite
```
@article{wu2026ven-vl,
  title={VEN-VL: A Visual Ensemble MoE Framework for Effective and Efficient Multi-Modal Understanding},
  author={Wu, Yinghao and Luo, Zhuoyan and Yu, Yiyao and Yu, zhaojian and Yang, Yujiu and Zhang, Xiao-ping},
  journal={arXiv preprint arXiv:2605.25952},
  year={2026}
}
```
