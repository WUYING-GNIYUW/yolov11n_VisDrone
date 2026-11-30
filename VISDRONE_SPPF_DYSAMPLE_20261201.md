# SPPF-20261117 与 P4/P3 动态上采样的组合实验

本分支的组合方案是 **原 SPPF + P4/P3 两级 DySample**。
单级方案单独位于 `SPPF-DySample-P3-20261201` 分支；两个分支均使用
`ultralytics/cfg/models/11/yolo11n-visdrone-sppf-dysample.yaml` 作为组合训练入口，请在对应工作树运行。
两者均已实现并完成 CPU 工程验证，**尚无 VisDrone 全量训练结果，不能据此声称 mAP 提升或组合最优**。
目标是检验上下文来源选择与上采样位置学习能否互补，优先改善组合效果。

日期：2026-12-01。本地分支：`SPPF-DySample-P4P3-20261201`。
工作目录：`C:/Users/Administrator/yolov11n_VisDrone/.worktrees/SPPF-DySample-P4P3-20261201`。
从本地 `main` 的 `55989f76c1e85c192ba12cb3e533e3de842a2301` 新建工作树后，快进到
`SPPF-DySample-20261201` 的 `374c7a6a3863d2d7f1910419594dcd07b9491588`，再拆分本分支配置。
SPPF 来源为 `SPPF-20261117` 的 `809c94906e47f2ce218cf5b9bb19de56188de4fb`。
只交付本地分支，不推送、不创建 PR。

## 已有实现与本轮选择

原 SPPF 对每个通道、每个输出位置，在 5/9/13 嵌套窗口中依次选最大值，排除此前选过的空间索引。
它保留三个不同来源的响应，但这些来源不一定是不同目标，也不一定来自前一窗口以外。
本分支的 `SPPF` 类 AST 与源分支完全一致，没有把新池化冒充原模块。

已检查现有 C2PSA、Concat、两两组合、三模块组合和 20261119 synergy 分支的源码/报告。
此前已有容量约束、value 更新约束、均值守恒重组以及跨源查询/键值设计。本轮不重复这些路径。
旧报告引用的涨点反馈未得到本轮原始日志核实；不能将不同报告里的数字拼成可靠的组合排名。
当前没有用户原始 `results.csv`、训练 `args.yaml`、训练权重或本地 VisDrone 数据路径。
发现的旧 `trainer_smoke` 结果属于工程冒烟检查，不作为 VisDrone 精度证据。

**激活混杂已实测确认**：标准 YOLO11 短 SPPF 配置 `[1024, 5]` 会由解析器设置 SiLU；
旧优化配置 `[1024, 5, 3, False, True]` 使用 Identity。
本轮组合保留旧实验的 Identity。关闭选峰时必须使用长配置
`[1024, 5, 3, False, False]`，才能保持激活一致。
标准 SiLU 基线单独列出，不能用它计算“只有选峰变化”的交互效应。

## 论文依据与相似性边界

网页检索工具本轮未返回可读内容；以下通过直接读取 arXiv 原文、作者官方代码和 PyTorch 官方文档核验。
这是一组针对机制的文献核对，不是截至本日的穷尽检索，也不据此主张首创。
原始阅读材料保存在原组合工作树的忽略目录 `../SPPF-DySample-20261201/runs/research/`。

| 来源                                                                                                        | 实际核验                                    | 与现有 SPPF 的联系及本轮用途                                                                                              |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Top-K Pooling with Patch Contrastive Learning for Weakly-Supervised Semantic Segmentation，arXiv:2310.09828 | 正文 §3.2，选每类最高 K 个 patch 分数求平均 | 最接近“避免一个强响应独占结果”的思想；它是弱监督分割的 patch→image 聚合，不等同于嵌套窗口排峰，不是 VisDrone 检测涨点证据 |
| Detail-Preserving Pooling in Deep Networks，CVPR 2018，arXiv:1804.04076                                     | 摘要                                        | 自适应保留局部结构细节的先例；仅作研究动机，不据摘要复现算子或推断当前模型收益                                            |
| Learning to Upsample by Learning to Sample，ICCV 2023，arXiv:2308.15085                                     | 正文 §3.2–3.5、§4.2；官方 `dysample.py`     | 通过分组采样、分散初始位置及缩小偏移尺度改善上采样，涉及重复采样与边界错误；采用其 LP、静态尺度、4 组版本                 |
| Frequency-aware Feature Fusion for Dense Image Prediction，TPAMI 2024，arXiv:2408.12879                     | 正文 §IV-D/IV-E；官方 README                | 支持检查上采样后的类别一致性和边界位置；完整方法含低通、重采样、高通，本轮没有实现或声称复现完整 FreqFusion               |

来源入口：

- `https://arxiv.org/html/2310.09828`（§3.2）
- `https://arxiv.org/abs/1804.04076`（摘要）
- `https://arxiv.org/html/2308.15085`（§3–4）
- `https://github.com/tiny-smart/dysample`（作者实现及 MIT 许可证）
- `https://arxiv.org/html/2408.12879`（§IV-D/IV-E）
- `https://github.com/Linwei-Chen/FreqFusion`
- `https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.grid_sample.html`

选择 DySample 是为了让原 SPPF 的上下文选择与 Neck 的空间位置学习分工。论文的检测结果来自其他实验设置，
不能移植成 YOLO11n/VisDrone 的预期涨点。DySample 是已有方法，本次是组合适配与消融设计，不是新算子。

## 实际结构

```text
P5 C3k2 → 原 distinct SPPF → 原 C2PSA → DySample 上采样至 P4 → 原 Concat/C3k2
                                                          ↓
                                                  DySample 上采样至 P3
                                                          ↓
                                                  原 Concat/C3k2 → 原检测头
```

本分支配置同时替换整体第 11、14 层，即 `head[0]`、`head[3]`，分别负责上采样至 P4 和 P3。
层索引、通道数、三尺度检测头和原预训练参数位置均保持一致。
DySample 根据输入特征预测 `2 × 4 × 2² = 32` 个偏移通道，以双线性采样输出两倍尺寸。
初始化是标准差 0.001 的小随机权重，接近双线性上采样，**不等于原 nearest 初始化**，因此加入 bilinear 对照。

SPPF 降低同一强峰在尺度分支内的重复选择；DySample 学习后续上采样位置，这是待验证的互补假设。
SPPF 的峰值索引没有传递给 DySample，不能宣称逐峰精确搬运。
`0.25 × offset` 是偏移缩放，并非严格上界，也不保证采样位置互斥。
动态采样仍可能混入背景或平滑掉弱小目标，选择不同位置本身不是精度保证。

DySample 在半精度输入下使用 FP32 坐标与采样，输出转回输入 dtype；FP64 输入保留 FP64。
这一数值处理是与作者代码的工程差异。没有增加依赖或改动训练/损失循环。
新增类放在既有 `conv.py`，解析器只注入输入通道，不重复缩放通道，也不为单模型添加特殊训练入口。
本轮 Python 净增 82 行，其中包含复用原 SPPF 的 30 行与 DySample/注册的 52 行；
现有 `nn.Upsample` 不包含可训练偏移，不能通过删除代码实现该实验。原生模型 YAML 不支持继承，
本分支保留基线、原 SPPF 和 P4/P3 组合配置。本次拆分仅调整 YAML 和本报告，Python 实现沿用原组合分支。

| 配置（位于 `ultralytics/cfg/models/11/`） | 用途                          | 从 YAML 构建的参数量 | 官方权重加载后的参数量 |
| ----------------------------------------- | ----------------------------- | -------------------: | ---------------------: |
| `yolo11n-visdrone-baseline.yaml`          | 原始 SiLU 基线                |            2,591,790 |              2,607,070 |
| `yolo11n-visdrone-sppf-distinct.yaml`     | 复现旧 SPPF，Identity         |            2,591,790 |              2,607,070 |
| `yolo11n-visdrone-sppf-dysample.yaml`     | 本分支：SPPF + P4/P3 DySample |            2,604,142 |              2,619,422 |

加载器恢复官方分类塔宽度后参数量会变化，必须采用同一统计口径。
本分支新增 12,352 参数；这不代表相同幅度的时延或显存增长。

## 消融与训练

先比较以下四组：激活匹配的基线 B、旧 SPPF S、DySample D、组合 SD。
随后用 bilinear 对照区分普通插值变化与学习偏移的贡献，再与 `SPPF-DySample-P3-20261201` 分支比较。

| 组别 | SPPF 长参数行末尾 `distinct_pool` | 第 11、14 层                  | SPPF.cv1 激活 |
| ---- | --------------------------------- | ----------------------------- | ------------- |
| B    | False                             | nearest                       | Identity      |
| S    | True                              | nearest                       | Identity      |
| D    | False                             | DySample                      | Identity      |
| SD   | True                              | DySample                      | Identity      |
| L    | False                             | bilinear，align_corners=False | Identity      |
| SL   | True                              | bilinear，align_corners=False | Identity      |

在新工作树根目录运行以下 Python 代码即可生成六组配置。此步骤仅生成 YAML，不启动训练。

```python
from copy import deepcopy
from pathlib import Path
from ultralytics.utils import YAML

source = YAML.load("ultralytics/cfg/models/11/yolo11n-visdrone-sppf-dysample.yaml")
output = Path("runs/ablations_20261201")
output.mkdir(parents=True, exist_ok=True)
for distinct in (False, True):
    for up in ("nearest", "bilinear", "dysample"):
        cfg = deepcopy(source)
        cfg["backbone"][9][3] = [1024, 5, 3, False, distinct]
        for index in (0, 3):
            cfg["head"][index][2:] = ["DySample", [2, 4]] if up == "dysample" else ["nn.Upsample", [None, 2, up]]
            if up == "bilinear":
                cfg["head"][index][3].append(False)
        name = f"yolo11n-visdrone-{'sppf' if distinct else 'identity'}-{up}.yaml"
        YAML.save(output / name, cfg)
```

以上六组同时改变第 11、14 层，确保 B/S 中两级都恢复 nearest，L/SL 中两级都使用 bilinear。
标准 SiLU 基线直接使用交付的 baseline YAML；不要将 B 误标成标准 YOLO11n。

在用户原 CUDA 训练环境中运行。先把 `VD_DATA`、`VD_TRAIN_CFG`、`VD_WEIGHTS` 分别设为
原数据 YAML、原实验完整训练配置和同一份官方初始化权重的绝对路径。
下例保存为新工作树内的训练脚本运行，Windows 多进程需要保留主入口保护。

```python
import os
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    seed = 0
    name = f"sppf_dysample_p4p3_seed{seed}"
    project = Path("runs/visdrone_20261201")
    assert not (project / name).exists(), "使用新名称，保留已有实验。"
    model = YOLO("ultralytics/cfg/models/11/yolo11n-visdrone-sppf-dysample.yaml").load(os.environ["VD_WEIGHTS"])
    model.train(
        cfg=os.environ["VD_TRAIN_CFG"], data=os.environ["VD_DATA"],
        pretrained=os.environ["VD_WEIGHTS"], resume=False,
        seed=seed, project=str(project), name=name, exist_ok=False,
    )
```

先从目标 YAML 构建再加载权重。直接加载旧 SPPF 的 `best.pt` 构建模型不会自动加入 DySample。
如用 SPPF 的 best 权重微调，两组 S/SD 都要从该 checkpoint 初始化，另记为微调实验，不能和官方初始化混比。
保存每次的模型 YAML、提交、数据/权重 hash、实际 args.yaml 和 results.csv。

所有组固定数据转换规则、划分、图像尺寸、有效 batch、优化器、学习率、增强、训练预算和评估参数。
当前缺少原训练配置，不预设换用某个优化器、分辨率或 epochs 来制造结构收益。
正式结果至少使用相同的 0/1/2 配对种子，记录每类 AP、mAP50、mAP50-95、P/R、小目标漏检和同硬件速度/显存。
统一 best/last 规则，避免分别挑选每组最高 mAP50；拥挤场景的 `max_det` 也须全组一致。

对同一指标、同一种子，计算：

```text
组合是否改善旧 SPPF：Δ = mAP(SD) - mAP(S)
交互效应：I = mAP(SD) - mAP(S) - mAP(D) + mAP(B)
```

优先要求 SD 稳定超过 S 和 D，并满足部署预算。正交互效应支持协同；组合有用不必要求 I 必然为正。
以百分点报告差值，并汇总配对差值均值及样本标准差，不把单次 0.1–0.3 的波动当作确定改善。
PyTorch 官方说明 CUDA `grid_sample` 的反向可能不确定；固定 seed/`deterministic=True`
不保证逐位复现，应保留多次实验波动，不能将 CPU 检查当作 CUDA 验证。

## 已完成的工程检查

本次拆分已独立验证：DySample 位于第 11、14 层，SPPF 保留 Identity 与 distinct_pool，参数量为 2,604,142。
128×192 输入输出形状为 `(1, 14, 504)` 且数值有限；Python 源码与原组合分支逐字节一致，两个文档代码块语法及六组消融配置检查通过。

以下详细记录继承自原组合分支，覆盖 P3 和两级方案；表中标为 P3 的检查不代表已验证两级方案的同一功能。
原始检查文件保留在 `../SPPF-DySample-20261201/runs/validation/`，没有复制到本分支工作树。

环境：Windows，Python 3.12.2，PyTorch 2.15.0+cpu，Xeon E3-1270 v6，4 线程。
系统识别 RTX 5060，但当前两个 Python 环境的 torch 均不能使用 CUDA。
检查过的项目/相邻数据路径没有 VisDrone，F:/datasets 仅发现 COCO2017。本轮没有下载或启动全量训练。

| 检查                                                       | 结果                                                                                     |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| 从真实 main 与旧 SPPF 工作树独立捕获模型，再在新代码下加载 | 128×192、384×640 输出逐值一致；旧 pickle 也一致                                          |
| SPPF 类 AST 与原分支                                       | 完全一致                                                                                 |
| DySample 与作者 LP/static 代码相同权重比较                 | 四种尺寸/scale/groups 下 FP32 输出最大差 0，输入与偏移梯度容差通过                       |
| 偏移置零、常量空间/矩形输入                                | 与双线性 align_corners=False 对照一致                                                    |
| FP64 gradcheck、FP16/BF16 单模块反传                       | 通过                                                                                     |
| 官方 yolo11n.pt 迁移                                       | P3 组合 493/502 个 state 条目；原 Backbone/Neck 378 个张量逐值一致                       |
| Trainer 按模型 YAML 重建及权重迁移                         | 结构与全部状态保留                                                                       |
| 640×640、384×640、128×192 完整前向                         | 形状正确、输出有限                                                                       |
| 合成小框上的真实 v8DetectionLoss + SGD                     | P3 组合 5 步完成，SPPF/offset 梯度非零且有限，offset 参数实际更新                        |
| CPU BF16 autocast 下检测损失反传                           | 有限损失、有限梯度                                                                       |
| BN 融合、保存/重载                                         | 融合容差通过，pickle 重载逐值一致                                                        |
| P3 组合的公开 TorchScript 动态导出和重载                   | B=1/2，128×192、192×256、384×640 通过 rtol=atol=1e-4；最大绝对差 0.00394，不能说逐值相同 |
| 两级组合                                                   | 640/矩形前向、真实检测损失和 SGD 通过，第 11/14 层偏移梯度均非零                         |
| API 文档生成与两个模块 docstring 渲染                      | 引用页更新，无缺失参数类型                                                               |

P3 组合五步合成检测损失约为 27.39、28.19、21.72、16.34、16.73。
它们验证优化路径可用，不能证明真实数据收敛，更不是检测精度。
没有完成全量 VisDrone、CUDA AMP/DDP、最低 Python/PyTorch 版本或 ONNX/TensorRT/CoreML 测试。

同一进程 FP32、640、B=1，预热 3 次、交错测量 9 次中位数；含解码，不含图像预处理/NMS：

| 模型                  | CPU 前向中位数 |
| --------------------- | -------------: |
| 标准 SiLU 基线        |       97.90 ms |
| Identity 基线 B       |       96.96 ms |
| Identity + DySample D |       94.03 ms |
| 原 SPPF S             |      155.62 ms |
| SPPF + bilinear SL    |      161.25 ms |
| SPPF + P3 DySample SD |      165.38 ms |

这是短测，有系统噪声，D 比 B 快几毫秒不能据此认定加速。没有测两级方案时延或 GPU 峰值显存。
原 SPPF 的 13×13 unfold 在 640 输入 FP32 下仅展开张量约 33 MiB/样本，此成本仍存在。
通用 FLOPs 统计可能漏掉 unfold/scatter/grid_sample，不能只靠参数量或导出日志中的 GFLOPs 评价开销。

原始记录在 `../SPPF-DySample-20261201/runs/validation/` 下的 `results.json`、`export.json`、`p4p3.json`；
`capture.py`、`verify.py`、`export.py`、`p4p3.py` 保留本地复核步骤，均在忽略目录内，不新增项目测试框架。
静态检查使用 Ruff 0.14.1 的 docs 工作流规则、Prettier 3.9.9 和 `git diff --check`。

文档生成器在 Windows 上产生的无关 mkdocs 导航改动已还原。
首次导出跟随权重的 `pt_path` 写入了旧验证目录
`../_validation_20261117/yolo11n.torchscript`；该路径可能覆盖既有临时导出，未修改 `.pt` 权重或旧分支源码。
随后修正本地导出脚本，最终产物位于 `../SPPF-DySample-20261201/runs/validation/sppf-dysample.torchscript`。

## DySample 上游许可

本实现适配作者 LP/static 算法，省去未使用的 PL/dynamic-scope 分支。上游许可证随此实验一并保留：

```text
MIT License

Copyright (c) 2023 Wenze Liu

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
```
