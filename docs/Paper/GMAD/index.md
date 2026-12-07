---
title: GMAD
date: 2026-12-06
tags:
  - demosaicing
  - hard patch检索
---

# Generative Model-Assisted Demosaicing for Cross-multispectral Cameras

## Gap

- 真实的mosaic数据难以获得真实GT
- 跨相机的msfa格式各有差异，让迁移变得困难
- 插值相关方法在复杂的场景中容易引入伪影

## 整体pipeline

- 使用大量的合成数据进行预训练
- 使用生成式模型生成伪标签，然后通过重采样对齐原mosaic来检测
- 让预训练模型经过微调来适应不同多光谱相机的参数（结果还是要用伪配对数据集来配对）

> DIP是什么？

## 作者是如何去除纹理恢复中的伪影的？

frequency-domain hard patch selection algorithm

现有的三种伪影类别：

- 周期伪影
- 亮度伪造
- 摩尔纹

使用FFT，将图像映射到频域，将最低频shift到图像中心，设定$T_{var}$和数量阈值去选择困难patch，在最后的微调阶段仅使用hard patch进行微调

> 有一个实现细节是使用了GaussianBlur进行了噪声的抑制，作者认为Hard Patch往往出现在中高频部分，而最高频的那部分往往是噪声