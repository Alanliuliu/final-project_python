# NumPy OpenCLIP Final Project

基于纯 NumPy 实现的 fine-tuned OpenCLIP（ViT-B-32）图像/文本检索项目。  
本项目完成了课程 OpenCLIP Student Lab 中的全部 9 个 TODO（45 个步骤），实现图像编码、文本编码、余弦相似度检索与对称 CLIP 对比损失。

## 项目简介

- 模型：ViT-B-32 fine-tuned，151,277,313 个参数，float32
- 图像塔：12 层 Transformer，宽度 768，12 个注意力头
- 文本塔：12 层 Transformer，宽度 512，8 个注意力头
- 共享嵌入空间：512 维，图像和文本向量均做 L2 归一化
- 图像输入：`[B, 3, 224, 224]`
- 文本输入：`[B, 77]`（BPE token，最大长度 77）
- 实现约束：只使用基础 NumPy、Pillow 与 Python 标准库，不使用 PyTorch、open_clip、SciPy、regex、ftfy 等库

## 实现内容

| 文件 | 内容 |
|---|---|
| `image_encoder.py` | TODO-01 ~ TODO-06：patch 切分、多头注意力、TransformerBlock、图像编码与 L2 归一化 |
| `text_encoder.py` | TODO-07：12 层因果文本 Transformer、EOT 池化、文本投影与 L2 归一化 |
| `clip.py` | TODO-08 ~ TODO-09：图像-文本余弦相似度矩阵、对称 CLIP 对比损失 |
| `preprocess_image.py` | 课程提供的图像缩放、中心裁剪与归一化 |
| `preprocess_text.py` | 课程提供的原始 BPE 分词、caption + headline 拼接与 token 编码 |
| `test.py` | 课程提供的参考校验、10 个检索案例测试、交互检索与结果导出 |
| `demo_data/` | 10 张演示图片、对应文本、10 个精选案例与教师参考嵌入 |

### 关键实现

- `ImageEncoder.patchify`：将 `[B, 3, 224, 224]` 拆成 49 个 `32×32` patch，得到 `[B, 49, 3072]`
- `MultiHeadAttention`：QKV 投影、缩放点积注意力、数值稳定的 softmax、多头合并与输出投影
- 文本塔使用 `causal=True` 的因果注意力；图像塔使用 `causal=False` 的双向注意力
- 文本塔在每个样本的第一个 EOT token（ID `49407`）处池化
- `visual.proj` 与 `text_projection` 按 `[in, out]` 布局直接相乘，不转置；其他线性层权重按 `[out, in]` 布局使用 `.T`
- 对称 CLIP 损失同时计算 image → text 与 text → image 两个方向的交叉熵

## 运行方式

### 1. 环境依赖

已验证环境：

- Python 3.15.2
- NumPy 2.5.5
- Pillow 12.3.0

安装依赖：

```powershell
pip install numpy pillow
```

### 2. 准备模型权重

模型权重 `openclip.npz` 约 585 MB，超过 GitHub 单文件 100 MB 限制，因此没有上传到本仓库。  
运行前请将课程提供的 `openclip.npz` 放到项目根目录，与 `test.py` 同级。

### 3. 运行校验

```powershell
python test.py --check
```

### 4. 文本检索图片

```powershell
python test.py --text "a panda relaxing at the Chengdu Research Base of Giant Panda Breeding"
```

### 5. 图片检索文本

```powershell
python test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

### 6. 交互模式

```powershell
python test.py --interactive
```

交互模式下直接输入文字或粘贴图片路径，输入 `q` 退出。

### 7. 导出检索结果

```powershell
python test.py --text "a panda relaxing at the Chengdu Research Base of Giant Panda Breeding" --output results
```

导出目录中会包含检索到的图片、对应文本以及 `results.json`。

## 验证结果

在当前环境中运行 `python test.py --check` 的结果：

- 退出码：`0`
- 精选检索案例：`10/10` Top-1 命中
- token 序列：与教师参考完全一致
- 图像嵌入最大绝对误差：`3.614e-07`
- 文本嵌入最大绝对误差：`2.608e-07`
- 图像/文本嵌入 L2 范数范围：`[0.999999940, 1.000000000]`
- 对称 CLIP loss：`1.2921942248535493e-05`

额外检查结果：

| 检查项 | 结果 |
|---|---|
| 文本 → 图片查询（大熊猫示例） | Top-1 命中，相似度 `0.798623` |
| 图片 → 文本查询（同一张大熊猫图） | Top-1 命中 caption/headline，相似度 `0.811886` |
| 10×10 演示小图库对角检索 | image→text 10/10，text→image 10/10 |
| `--interactive` 交互模式 | 正常运行并退出 |

> 注意：`demo_data` 中的 10 个案例是精选的 fine-tuned 成功样例，用于验证代码正确性，不代表 20,000 条数据集的总体准确率。

## 项目结构

```text
final-project_python/
├── clip.py                 # CLIP 相似度与对称对比损失
├── image_encoder.py        # 视觉塔：patch、注意力、Transformer 与图像编码
├── text_encoder.py         # 文本塔：因果 Transformer、EOT 池化与文本编码
├── preprocess_image.py     # 图像预处理
├── preprocess_text.py      # BPE 文本预处理
├── test.py                 # 参考校验、检索与交互入口
├── demo_data/
│   ├── cases.json          # 10 个检索案例
│   ├── reference.npz       # 教师 FP32 参考嵌入与 tokens
│   ├── rebuild.py          # 演示数据恢复脚本
│   ├── README.md
│   └── images/             # 10 张演示图片
├── .gitignore
└── README.md
```

## 说明与限制

- 本仓库只包含推理与损失计算代码，不包含模型微调训练代码。
- `openclip.npz` 未上传，需要从课程材料中获取并放到项目根目录。
- `data.csv` 与完整 20,000 条数据集未包含在本仓库中。
- `python test.py --full-gallery` 需要同级目录中的 `datasets/sources.csv` 与 `openclip_teacher/runs/current/gallery.npz`，当前仓库不包含这些文件。
- 本项目基于课程提供的 OpenCLIP Student Lab 骨架完成，仅用于课程学习与展示。
