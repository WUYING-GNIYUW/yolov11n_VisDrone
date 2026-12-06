# Concat-Fusion 基线的 P2 定向复查与改进

检索与设计冻结日期：2026-12-04。基线：`Concat-Fusion-20261203@561e3e3524a4`。
本报告替代旧的融合说明，并保留其结构作为共同实验基线。
当前工作树实现：`Concat-Coupling-20261204`。

## 结论与证据边界

本轮采用两个**独立实验分支**，都只替换现有 `Concat._forward_exchange` 的 P2 粗尺度交互。
P3 conservative、Backbone、C3k2、SPPF、C2PSA、Detect、训练损失及层编号沿用 Fusion 基线。
两个候选分别研究“过强的源间收缩”和“跨来源通道编号不对应”，不把两种改动叠加。
这属于有明确约束的研究实现；可逆耦合、通道相关性、图扩散本身均不是本项目首创。
未检索到相同完整算子链的公开 YOLO11+VisDrone 实现，不等于已经证明学术首创。

用户报告的实验排序是 Fusion 优于 Innovative 融合版，且加入 20261116 的 Concat 后有提升。
目前工作区没有相应 `results.csv`、训练 `args.yaml` 或训练后的 `best.pt`，因此不填写虚构的指标，
也不将以下结构风险写成已经定位的精度下降原因。本轮验证数值、梯度、迁移与执行开销；精度需受控训练确认。

## 1. 首先核实训练版本

2026-12-04 执行 `git fetch origin` 后：

| 对象                                                       | 实际内容                                                                                               |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `Concat-Fusion-20261203` / `origin/Concat-Fusion-20261203` | `561e3e3524a4`；P3 conservative + P2 exchange，P2 C3k2 位于 25，Detect 位于 26                         |
| `origin/Concat-P2-Innovative-20261204`                     | `05fb66d3dd65`；与 `origin/P2-Innovative-20261203` 指向同一个提交，提交树没有稀疏采样、没有融合 Concat |
| `P2-Innovative-20261203` 已提交内容                        | paired C3k2；其模型相关 diff 与 `C3k2-20261202` 一致                                                   |
| 本地 `.worktrees/P2-Innovative-20261203` 未提交内容        | `P2SparseAlign`、解析器注册、baseline/sparse/sparse-full YAML；这些也纳入审查                          |
| 本地 Synergy 工作树未提交内容                              | 语义能量引导细节、跨源 C2PSA 与 pooled KV；也纳入排重                                                  |

分支名称不足以确定实际训练结构。需要训练机的确切 YAML、代码 SHA/patch、预训练加载日志及评估协议，
才能把用户的排序归因到一个确定实现。这里没有修改上述旧工作树或旧分支。

## 2. 结构分析：为什么融合可能有收益，为什么继续堆模块可能退化

### 已由代码确认

1. Fusion 的 P3 conservative 通过横向特征引导语义局部重组，更新在每个 2×2 cell 内均值为零；
   P2 exchange 更新则在每个 cell 内为常数。两者处理的空间分量不同，因此存在互补的结构基础。
   这仅说明“可能互补”，不能证明用户看到的增益由它单独造成。
2. Fusion 的 P2 输入为两路各 64 通道，经拼接得到 128 通道，再由 C3k2 输出 64 通道。
   本地 sparse 版本先把 P3 语义投影至 32 通道，再与 64 通道 P2 拼成 96 通道。
   这是容量和输入基底变化，不能当作只替换上采样算子的同条件消融。
3. 稀疏版本采用两点双线性采样，初始偏移为非零；无“原最近邻语义 + 零初始残差”的保真路径。
   因而初始化输出已经不同，2×2 语义均值也不再受原约束保护。
   这使背景混合、邻近小目标串扰成为风险，不是双线性采样必然有害的结论。
4. paired C3k2 使用 `[F(a+b)-F(a-b)]/2`；相对于 b 的偶响应被消去。
   共有语义或弱目标响应并不必然是噪声；在已经重组过的输入上再次消去一类响应，可能使表示过于受限。
   两路合批虽然只更新一次 BN，但统计分布变成了 a+b 与 a-b 的混合，仍不同于原 Bottleneck。
5. sparse 把 P2 C3k2 从 25 改到 24，Detect 从 26 改到 25；直接按 state_dict 键迁移 Fusion 权重时，
   P2 与检测头不能视为自动完整复用。必须检查迁移键和形状，不能只看“成功加载”。
6. Fusion 的现有 exchange 对同编号通道相减。相同形状不能证明 Backbone P2 与 Neck P3 的通道具有相同语义。

### 原 exchange 的可计算风险

记 D 为 2×2 平均池化，U 为最近邻 ×2，S 为上采样语义，L 为横向 P2。
令 s=D(S)、l=D(L)、d=L-U(l)，a=D(mean_channel(|d|))。
原算法为：

```text
r = 0.5 a / (a + mean_channel(|l-s|) + eps)
s' = s + r(l-s)
l' = l - r(l-s)
l' - s' = (1-2r)(l-s)
```

它保留两路和、各自 cell 内细节，但 r 接近 0.5 时粗尺度差异被强烈压缩。
例如固定 a=10、所有通道 |l-s|=0.01 时，差异约缩至原来的 0.001 倍。
这描述数学行为；没有训练特征统计，不能断言真实模型一直处于这个区域。

### 仍需实验区分

保持数据 split、ignore-region 处理、输入尺寸、batch、优化器、epoch、增强、种子、预训练来源、
NMS 与 max_det 一致；核对小目标 AP/Recall、每类 AP、背景误检、定位误差与重复检测。
至少用相同三组 seed 比较均值和标准差。旧 sparse 需要分离：语义压缩、采样、paired C3k2、P3 conservative，
否则无法把下降归因给其中一项。不得把别的论文分数直接与本项目横比。

## 3. 本次定向检索

近三年窗口为 **2023-12-04 至 2026-12-04**；更早论文只用于追溯算子来源。
已查询 arXiv 的 VisDrone、YOLO11/YOLOv11、invertible feature fusion、channel transport/fusion 等检索，
Crossref 的近三年 YOLO11/P2 与 YOLOv8/YOLOv10/VisDrone 条目，以及 GitHub 的相关公开仓库。
具体正文/摘要、官方算子代码与检索响应保存在 `.worktrees/_validation_fusion_20261204/`。
初次网页检索未返回可用内容，先直接读取出版社、arXiv、官方 GitHub；收尾复查时网页工具恢复，并补查更接近的 lifting 与图融合方法。
Crossref 只作发现索引；部分 MDPI 页面被拒绝访问，CVPR 全目录下载不完整，未将它们冒充已核验的正文。

| 方法                       | 来源与核验深度                             | 与本任务直接相关的结论                                                                                                                                                                       |
| -------------------------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ADMSF-YOLO，2026 [R1]      | Springer 正文                              | YOLO11s/VisDrone；DSR-C3k2、归一化标量多尺度融合、上采样前调制，以及 P2/P3/P4 头重分配；证明 YOLO11+P2+融合已有明确先例，本文不复用它的模块                                                  |
| YOLO-Drone，2025 [R2]      | arXiv 原文摘要                             | YOLOv11n/VisDrone 的 GhostHead；属于 Head 轻量化先例，不是本次的粗尺度双源交换                                                                                                               |
| FDM-YOLO，2025 [R3]        | arXiv 原文摘要                             | YOLOv8/VisDrone；高分辨率检测层、Fast-C2f、DySample、EMA；因此“动态上采样+小目标头”不是新方向；摘要未提供可归因给单项的完整协议                                                              |
| DASSF，2024 [R4]           | arXiv 原文摘要                             | YOLOv8/VisDrone；动态尺度序列融合、x-small head、DyHead，明确针对密集、遮挡与模糊目标                                                                                                        |
| LAF-YOLOv10，2026 [R5]     | arXiv 2609.14560 原文摘要                  | 直接报告多模块组合失效及 P2/-P5 与轻量 Backbone 的交互损失；它与同作者较早 2602.13378 版本的结果叙述不同，不能只引用早期正结果。这里只采用 2609.14560 的 v2（2026-11-18 更新）的组合风险结论 |
| ReDHF，2026 [R6]           | arXiv 摘要，作者标注 NeurIPS 2026 accepted | VisDrone 等 tiny detection；高分辨率恢复伴随背景噪声，采用可变形融合、辅助监督、query 交互；不能把恢复 P2 当作自动增益                                                                       |
| FRFDet，2026 [R7]          | arXiv 原文摘要                             | 无人机检测的双向采样与按模型尺度区分加法/乘法融合；不同容量模型可能需要不同融合方式。摘要不能用于确认与本方案完整算子等价                                                                    |
| FreqFusion，2024 [R8]      | arXiv 摘要及可获取正文                     | 自适应低通、偏移取样、自适应高通；目标是类别内部一致性与边界。简单套高低频分解或改插入位置判为弱创新                                                                                         |
| XCiT，2021 [R9]            | arXiv + 官方 `xcit.py` 的 XCA              | 通道相关性、QKV 投影、L2 归一化、softmax、单源值混合；是候选 B 的重要基础近邻，早于三年窗口                                                                                                  |
| CMX，2022/2023 [R10]       | arXiv + 官方 `models/net_utils.py`         | 两来源特征校正与通道上下文交互；有学习投影和 softmax，上下文交换后再混合；不是本次同一关联矩阵两向守恒通量                                                                                   |
| i-RevNet，2018 [R11]       | arXiv + 作者 `models/iRevNet.py`           | 可逆表示不是新概念；候选 A 只设计现有 P2 exchange 的可恢复顺序更新，不复制整套可逆 Backbone                                                                                                  |
| LiftPool，ICLR 2021 [R13]  | arXiv 全文公式 2/3、10/11                  | 偶奇采样拆分后使用可学习 predict/update 得到频率子带，再逆变换；A 不分解偶奇样本、不学习子带滤波器，不把池化输出代替原特征                                                                   |
| WEYOLO，2026 [R14]         | Remote Sensing 正文 3.2                    | VisDrone 直接先例；Backbone 的 FaLH 采用行/列 lifting、深度卷积与点卷积、子带注意力、通道融合；A 是两条已有特征的 cell 均值顺序凸耦合，输出分辨率不变                                        |
| LLWB YOLOv11，2025 [R15]   | Sensors 正文 3.1/3.2                       | 唐卡检测；可学习 lifting 小波、子带注意力、LLWB_Down/Up；证明 YOLO11 已有 lifting，不得宣称首次把 lifting 引入 YOLO11                                                                        |
| GDSTrack，IJCAI 2025 [R16] | 正式论文页正文                             | RGB-T tracking 采用跨模态相似性构图、图融合与时序去噪；B 是单帧通道图的成对通量，不是其空间图或生成式时序扩散                                                                                |

公开实现核查：GitHub `buseinc/skyvision` 的 `configs/yolo11m-p2.yaml` 是明确的 YOLO11+VisDrone P2 四头配置 [R12]。
GitHub 仓库搜索也找到 P2+CBAM 等项目，但不将仓库自述分数当作论文证据。
对“YOLO + invertible”“YOLO + channel + diffusion”的仓库元数据检索未找到本次完整算子链；
该检索不是全 GitHub 代码级穷举，因此结论仅限于已核验来源。

## 4. 候选相似性审查

| 候选设计                                                       | 最接近的论文                                          | 相同部分                                       | 不同部分                                                                                                                                                                  | YOLO11/VisDrone 中是否已有                                                                  | 是否建议实现                                             |
| -------------------------------------------------------------- | ----------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| A：P2 粗尺度顺序可恢复交换（Lifting）                          | i-RevNet、LiftPool、WEYOLO/LLWB；现有 Concat exchange | 双路耦合、保留输入信息的动机                   | 仅改 2×2 均值；系数完全来自保持不变的 lateral 细节，可由输出重算；先更新语义再以新语义更新 lateral；给出显式逆；不是套用可逆 Backbone 或更换模块位置                      | P2、YOLO11 lifting（LLWB）和 VisDrone lifting（WEYOLO）均已有；未核验到本次完整均值耦合算子 | 是，优先独立消融；创新主张限于具体约束和算子组合         |
| B：P2 跨通道双向守恒交换（Coupling）                           | XCiT、CMX、GDSTrack；现有 Concat exchange             | 通道相关性、跨来源信息交互                     | 先聚合 cell 均值并去空间均值，构造两源 C×C 非负相关矩阵；以最大度限制所有行列质量；同一矩阵及转置产生两向抵消通量；不使用 learned QKV/softmax；细节旁路与每格总通道和保持 | 通道注意力、跨源注意力均已有；未核验到该完整双向通量实现                                    | 是，单独验证通道假设；复杂度高于 A，不声称通道注意力首创 |
| C：再次给 P2 换 DySample/可变形采样，或在 C3k2 加普通高通/门控 | FDM-YOLO、DASSF、FreqFusion、ReDHF                    | 核心算子、层级、位置、交互与解决问题均大量重合 | 主要是名字、插入点或超参数；本仓库也已有 DySample、SparseAlign、local-edge、source-route、detail gate                                                                     | P2+动态融合已有；本仓库有直接尝试                                                           | 否，判为重复或弱创新，不实现                             |

逐项检查：A/B 的输入输出均处于 Neck 的 P2/4，插入位置与旧 exchange 相同；差异来自核心运算与信息流，
不是搬到新位置。A 从同步对称收缩变为依赖前一步结果的顺序耦合；B 从同编号通道差变为 C×C 对应下的双向通量。
A 保证该层可恢复，B 保证通道重编号等变与总通道和；两者的约束、风险及验证目标不同。
它们都不改 Backbone/Detect、不压缩 64 通道语义、不移除 P5、不增加检测头数量。

### 七项逐项核对

| 检查项               | A 与 i-RevNet / LiftPool / WEYOLO / LLWB                                                        | B 与 XCiT / CMX / GDSTrack                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 核心算子             | A 是由保持不变的 cell 细节确定系数的两步凸组合；近邻为卷积残差耦合或可学习偶奇 lifting 小波     | B 是去均值通道相关性、非负权重、最大度归一化、共享矩阵两向通量；近邻采用投影、softmax 通道上下文或空间图 |
| 运算顺序             | A 先混语义均值，再以新语义混 lateral 均值；LiftPool/WEYOLO/LLWB 为 split→predict→detail→update  | B 先提粗均值、构图、同时计算两向流出/流入，再把常数更新加回原特征；近邻通常值聚合后投影/混合             |
| 输入输出特征层       | A 是已经对齐的 P3↑ 与 P2，两路各 64×160×160，输出 128×160×160；近邻涉及单源偶奇子带及采样率变化 | B 同 A；XCiT 单层 tokens，CMX 两模态 tokens，GDSTrack 跨模态与时间                                       |
| 插入位置             | A 位于既有 Neck P2 Concat；近邻为可逆网络块、下采样/上采样或 Backbone 小波层                    | B 位于 Neck P2 Concat；近邻为 Transformer block、RGB-X 融合或 tracking 图模块                            |
| 信息交互             | A 原位细节恒定，更新只作用于均值，细节可用于输出侧重建系数；近邻不采用这组不变量                | B 用同一 W 与转置实现通道图守恒交换，取消同编号假设；近邻没有该固定度上限与两向流量约束组合              |
| 解决的问题           | 均有信息保持目标；A 针对当前 exchange 的差异收缩及旧 sparse 的额外变换                          | 均有跨来源融合目标；B 针对当前 exchange 的通道基底假设                                                   |
| 已有 YOLO11+VisDrone | 不能声称 P2、lifting 或可逆机制新颖；已查全文与实现中未见 A 的完整算子链                        | 不能声称通道注意力或图消息传递新颖；已查来源中未见 B 的完整算子链                                        |

这些差异足以区分本次工程消融与直接移植，但不能替代论文投稿所需的更广查新和真实增益证据。

## 5. 共同张量形状与数据流

640×640、10 类、YOLO11n：

```text
Neck layer 16:         P3 [B, 64, 80, 80]
nearest upsample 23:   S  [B, 64, 160, 160]
Backbone layer 2:      L  [B, 64, 160, 160]
Concat exchange 24:       [B, 128, 160, 160]
C3k2 layer 25:            [B, 64, 160, 160]
Detect layer 26:       P2/P3/P4/P5, strides [4, 8, 16, 32]
decoded prediction:      [B, 14, 34000]
```

保持原构图和 state_dict 结构，可以用同一份 Fusion 初始化做公平消融。
默认 `Concat(1)` 及 P3 conservative 不变；候选只在已经启用 exchange 的层生效。
复用原模型图，将现有 YAML 分别重命名为 lifting/coupling 入口，让训练日志明确标识实验。

## 6. 候选 A：顺序可恢复交换

使用上面的 D、U、s、l、d、a，令每张图的活动均值为 mean_spatial(a)：

```text
alpha = 0.5 a / (a + mean_spatial(a) + eps), 0 <= alpha < 0.5
s1 = s + alpha (l - s)
l1 = l + alpha (s1 - l)
S1 = S + U(s1-s)
L1 = L + U(l1-l)
output = concat(S1, L1)
```

由于更新在每格为常数，D 之外的细节保持，尤其 `L1-U(D(L1)) = d`。
因此可从输出 L1 重算同一个 alpha，显式恢复：

```text
l = (D(L1) - alpha D(S1)) / (1-alpha)
s = (D(S1) - alpha l) / (1-alpha)
L = L1 + U(l-D(L1))
S = S1 + U(s-D(S1))
```

固定细节时的粗尺度 2×2 混合矩阵行列式为 `(1-alpha)^2 > 1/4`；
`l1-s1 = (1-alpha)^2(l-s)`，不会像原同步形式那样趋近零。
两个新均值均为旧均值的凸组合，原位细节不变；不新增权重，不需要卷积、插值位移或额外缓存。
这种可恢复性只针对 exchange 层，不意味着整个 YOLO 网络可逆，也不保证检测精度。

取舍：不再保持原来的逐通道两路和，更新有先后顺序；仍使用同编号通道。
归一化依赖图像中的活动分布，背景纹理仍可能触发交换。必须用真实训练确认其代价。

## 7. 候选 B：跨通道双向守恒交换

展平 s、l 得到 `[B,C,N]`，其中 C=64、N=6400。
先对每个通道去除空间均值，再沿 N 做 L2 归一化，得 q、k：

```text
A = relu(q k^T)                                      # [B,64,64]
z = max(1, max_i sum_j A_ij, max_j sum_i A_ij)
W = A / z
rs = sum_j W_ij                                     # [B,64,1]
rl = sum_i W_ij                                     # [B,64,1]
alpha = 0.25 a / (a + mean_spatial(a) + eps)          # [B,1,N]
delta_s = alpha (W l - rs * s)
delta_l = alpha (W^T s - rl * l)
S1 = S + U(reshape(delta_s))
L1 = L + U(reshape(delta_l))
output = concat(S1,L1)
```

z 使所有行列度均不大于 1。每格所有通道的总通量为零，因此
`sum_channel(S1+L1)=sum_channel(S+L)`；各路 cell 内细节保持。
独立重排 S 和 L 的通道，只会相应重排输出，消除了原算法对同编号通道对应的依赖。
若去均值后的两源没有正相关，W=0，不强制建立 softmax 对应。
在固定 W/alpha 的条件下，图 Laplacian 的最大特征值不大于 2，
alpha<1/4 给出不低于 1/2 的最小混合特征值。
**W 依赖输入，因此这个条件谱界不能宣称完整非线性映射全局可逆。**

相对 A，B 额外需要三次 `[B,C,C] × [B,C,N]` 量级矩阵乘法（相关矩阵计算另一个排列），
在 640 下约 78.64M MAC、157.29M FLOPs；该手工值不含归一化、池化和逐元素运算。
关联矩阵只有 `[B,64,64]`，不是 `[B,25600,25600]` 的高分辨率全局空间注意力。
相关性可能主要反映背景共现，不能自动解释为类别语义对应；这是 B 的主要实验风险。

## 8. 实施与验证约定

两个分支均按仓库要求从 main 新建工作树，然后快进到 Fusion 基线；只在新工作树中修改。
分支分别为 `Concat-Lifting-20261204`、`Concat-Coupling-20261204`。
修改现有 `conv.py`、重命名现有模型 YAML 并更新本报告，不增加模块类、解析器分支、依赖或永久测试套件。
本轮实际验证结果见第 11 节。

三组训练使用 Fusion、A、B 的同一模型初始化和同一超参数，各跑同样的 seeds。
若从 COCO `yolo11n.pt` 开始，三者都应执行相同的加载流程，并记录未加载的 P2/Detect 权重；
若使用训练后的 Fusion checkpoint，三者做完全相同的继续训练实验，不能混同于从 COCO 开始的主消融。
输入尺寸、epoch、batch 以原 Fusion 实验为准，不在未取得日志时自设一套条件并据此比较。

## 9. 原文与实现来源

- [R1] ADMSF-YOLO，2026，Springer，DOI `10.1007/s44443-026-01395-x`，https://link.springer.com/article/10.1007/s44443-026-01395-x
- [R2] YOLO-Drone，2025，https://arxiv.org/abs/2511.10905
- [R3] FDM-YOLO，2025，https://arxiv.org/abs/2503.04452
- [R4] DASSF，2024，https://arxiv.org/abs/2406.12285
- [R5] Small Object Detection in Drone Aerial Imagery with LAF-YOLOv10，2026，https://arxiv.org/abs/2609.14560
- [R6] ReDHF，2026，https://arxiv.org/abs/2611.07994
- [R7] FRFDet，2026，https://arxiv.org/abs/2607.04125
- [R8] FreqFusion，2024，https://arxiv.org/abs/2408.12879
- [R9] XCiT，2021，https://arxiv.org/abs/2106.09681；作者代码 https://github.com/facebookresearch/xcit/blob/main/xcit.py
- [R10] CMX，2022/2023，https://arxiv.org/abs/2203.04838；作者代码 https://github.com/huaaaliu/RGBX_Semantic_Segmentation/blob/main/models/net_utils.py
- [R11] i-RevNet，2018，https://arxiv.org/abs/1802.07088；作者代码 https://github.com/jhjacobsen/pytorch-i-revnet/blob/master/models/iRevNet.py
- [R12] 公开 P2 配置，https://github.com/buseinc/skyvision/blob/main/configs/yolo11m-p2.yaml；仅用作公开结构存在性的证据

- [R13] LiftPool: Bidirectional ConvNet Pooling，ICLR 2021，https://arxiv.org/html/2104.00996v1
- [R14] WEYOLO，Remote Sensing 2026，DOI `10.3390/rs18081109`，https://www.mdpi.com/2072-4292/18/8/1109
- [R15] Enhanced Object Detection in Thangka Images Using Gabor, Wavelet, and Color Feature Fusion，Sensors 2025，DOI `10.3390/s25113565`，https://www.mdpi.com/1424-8220/25/11/3565
- [R16] GDSTrack，IJCAI 2025，DOI `10.24963/ijcai.2025/159`，https://ijcai.org/proceedings/2025/159

## 10. 修改前的全部分支审查快照

已获取并读取 70 个本地/远程分支引用对应的模型 diff，去重为 34 组；相同 diff 只列一行。
另检查所有已有工作树的未提交改动。原始逐组 diff、`branch-audit.json` 与两个未提交 diff
保存在 `.worktrees/_validation_fusion_20261204/`。

| 分支引用                                                                                                                                                                                                                                                                | SHA                        | 已有机制/排重依据                                |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------ |
| `C-SiLU-20261119`, `Concat-20261116`, `origin/Concat-20261116`, `origin/DB/C-SiLU-20261119`                                                                                                                                                                             | 106b8bddde43               | P3 conservative 重组；C-SiLU 别名                |
| `C2PSA-20261116`, `origin/C2PSA-20261116`                                                                                                                                                                                                                               | 749a3e9728c7               | C2PSA key capacity                               |
| `C2PSA-20261117`, `origin/C2PSA-20261117`                                                                                                                                                                                                                               | 33b364b49ae1               | C2PSA value-range 限制                           |
| `C2PSA-Concat-20261118`, `origin/C2PSA-Concat-20261118`                                                                                                                                                                                                                 | fe0aac9774f2               | capacity + conservative                          |
| `C2PSA-SPPF-20261118`, `origin/C2PSA-SPPF-20261118`                                                                                                                                                                                                                     | 942faa26b87e               | range + distinct SPPF                            |
| `C2PSA-SPPF-Concat-20261118`, `origin/C2PSA-SPPF-Concat-20261118`                                                                                                                                                                                                       | 8dbd6c34db1a               | capacity + distinct SPPF + conservative          |
| `C2PSA-combined-20261117`, `origin/C2PSA-combined-20261117`                                                                                                                                                                                                             | 306cda20d0c2               | capacity + range                                 |
| `C3k2-20261202`, `P2-Innovative-20261203`, `origin/C3k2-20261202`, `origin/Concat-P2-Innovative-20261204`, `origin/P2-Innovative-20261203`                                                                                                                              | 05fb66d3dd65, d313f24ed03c | P2 paired C3k2；不同 SHA 的模型 diff 一致        |
| `Concat-20261202`, `origin/Concat-20261202`                                                                                                                                                                                                                             | c80d27f7bb8b               | P2 对称均值 exchange                             |
| `Concat-Fusion-20261203`, `origin/Concat-Fusion-20261203`                                                                                                                                                                                                               | 561e3e3524a4               | 本次指定基线：P3 conservative + P2 exchange      |
| `Concat-SPPF-C2PSA-Synergy-20261119`, `main`, `origin/Concat-SPPF-C2PSA-Synergy-20261119`, `origin/codex/model-change-marker`, `origin/codex/visdrone-lcr-c3k2`, `origin/codex/visdrone-lg-c2psa-window-global`, `origin/exp/visdrone-yolo11n-antialias`, `origin/main` | 55989f76c1e8               | 提交树没有模型差异；另查本地未提交版本           |
| `P-C-20261118`, `origin/XR/P-C-20261118`                                                                                                                                                                                                                                | 43fc4fa6c330               | capacity / distinct SPPF / conservative 激活消融 |
| `S-C-20261118`, `origin/XR/S-C-20261118`                                                                                                                                                                                                                                | 50461421e2a9               | 对应组件开关消融                                 |
| `S-Identity-20261118`, `origin/DB/S-Identity-20261118`                                                                                                                                                                                                                  | bcd7281833bc               | 对应激活消融                                     |
| `S-P-20261118`, `origin/XR/S-P-20261118`                                                                                                                                                                                                                                | 953c31ae7b94               | 对应组件开关消融                                 |
| `S-SiLU-20261118`, `origin/DB/S-SiLU-20261118`                                                                                                                                                                                                                          | 36ffdc8d0504               | 对应激活消融                                     |
| `SPPF-20261117`, `SPPF-Identity-20261201`, `origin/SPPF-20261117`, `origin/SPPF-Identity-20261201`                                                                                                                                                                      | 809c94906e47               | SPPF 跨池化窗口排除已选位置                      |
| `SPPF-C2PSA-Concat-20261118`, `origin/SPPF-C2PSA-Concat-20261118`                                                                                                                                                                                                       | c8ac0f340484               | SPPF / C2PSA / Concat 组合                       |
| `SPPF-Concat-20261118`, `origin/SPPF-Concat-20261118`                                                                                                                                                                                                                   | 0477939b8979               | SPPF + Concat                                    |
| `SPPF-DySample-20261201`                                                                                                                                                                                                                                                | 374c7a6a3863               | distinct SPPF + DySample                         |
| `SPPF-DySample-P3-20261201`, `origin/SPPF-DySample-P3-20261201`                                                                                                                                                                                                         | 9826ef3687ae               | DySample P3 位置变体                             |
| `SPPF-DySample-P4P3-20261201`, `origin/SPPF-DySample-P4P3-20261201`                                                                                                                                                                                                     | 00668a453b0c               | DySample P4/P3 位置变体                          |
| `SPPF-SiLU-20261202`, `origin/SPPF-SiLU-20261202`                                                                                                                                                                                                                       | c45262034d00               | distinct SPPF 的 SiLU 变体                       |
| `VisDrone-capacity-ablation-20261118`                                                                                                                                                                                                                                   | cbb9e26d7090               | capacity 组合消融；无新独立算子                  |
| `origin/codex/visdrone-c2psa-local-global`                                                                                                                                                                                                                              | 4bd2c0cb554b               | C2PSA 局部/全局门控                              |
| `origin/codex/visdrone-c3k2-crp`                                                                                                                                                                                                                                        | 6fb9bf3e9f03               | C3k2 中间分支冗余投影抑制                        |
| `origin/codex/visdrone-combined`                                                                                                                                                                                                                                        | 27babcf3d975               | 多模块组合含 DiffGuidedConcat                    |
| `origin/codex/visdrone-neck-diff-fusion`                                                                                                                                                                                                                                | dc0dd9923b14               | 同编号特征差驱动互相补偿                         |
| `origin/dependabot/github_actions/dot-github/workflows/eviden-actions/clean-self-hosted-runner-1.4.44`, `origin/dependabot/github_actions/dot-github/workflows/slackapi/slack-github-action-4.1.0`                                                                      | 1baa07155809, 9174f308021f | 无任务相关模块机制；仅上游格式差异               |
| `origin/exp/visdrone-yolo11n-c2psa-centered`                                                                                                                                                                                                                            | 46ddb61eb4c2               | C2PSA 局部中心化                                 |
| `origin/exp/visdrone-yolo11n-source-route`                                                                                                                                                                                                                              | d7e2d43c7c55               | C3k2 分组来源投影、detail 旁路                   |
| `origin/exp/visdrone-yolo11n-sppf-residual`                                                                                                                                                                                                                             | 8e8aef0b1b22               | SPPF 残差与激活开关                              |
| `origin/feature/visdrone-c2psa-entropy-confidence`                                                                                                                                                                                                                      | 4501ba9c7fba               | C2PSA 注意力熵门控                               |
| `origin/feature/visdrone-yolo11n-local-edge`                                                                                                                                                                                                                            | 1c585c1b9578               | Conv 局部边缘调制                                |

## 11. 本轮实际验证结果

实现与分支创建于 2026-12-04，收尾检查于 2026-12-05；分支日期保留创建日。
环境：Windows、Intel Xeon E3-1270 v6、CPU、4 threads、PyTorch 2.15.0+cpu。
没有 CUDA，未进行 VisDrone 全量训练或评估。
数值验证使用 Python 3.14.3；其 TorchScript 路径有上游支持警告，因此另用 Python 3.12.2
验证最终命名的 YAML、公共保存/加载/导出，并全部通过。torch 2.15 仍提示 TorchScript 已弃用。
未验证 ONNX/TensorRT、CUDA AMP 或 Python 3.8 / torch 1.8 运行时。
数学不变量按实数推导，并用 FP64 核验；低精度加法有舍入误差，不保证位级可逆或位级守恒。

| 检查                                    | 结果                                                                                                          |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| 构图及 128×192 / 384×640 / 640×640 前向 | A/B 均通过，stride=[4,8,16,32]；640 输出 [1,14,34000]                                                         |
| 初始化与 Fusion 对照                    | 参数及 564 个 state_dict 张量逐元素一致；P3/P4/P5 特征逐元素一致                                              |
| 原始 YOLO11n 配置、默认 Concat          | 与 Fusion 基线代码下的输出逐元素一致；默认 Concat 等于 torch.cat                                              |
| 真实 v8DetectionLoss                    | 含相邻小框、多类别目标；全部可训练参数梯度有限；SGD 更新通过                                                  |
| 空标注、混合精度                        | 空标注反传通过；FP16/BF16 算子反传、CPU BF16 全模型前向通过                                                   |
| A 的算子性质                            | 两路 cell 细节保持、平坦 lateral 恒等、显式逆、差异缩放公式、FP64 gradcheck 通过；逆恢复最大误差 4.44e-16     |
| B 的算子性质                            | 两路 cell 细节保持、总通道和保持、独立通道重排等变、零相关不强制交换、FP64 gradcheck 通过                     |
| 保存与融合                              | torch.save/load 输出逐元素一致；fuse 最大绝对差 A/B 均为 7.63e-6                                              |
| TorchScript                             | 两组形状与 batch=1/2 一致性通过                                                                               |
| 官方 COCO 权重迁移                      | 三组同样迁移 378/564 张量；完整初始化逐元素一致；Trainer 所用 DetectionModel 重建状态一致                     |
| Python 3.12 公共 API                    | 最终 YAML 构图与基线相同；YOLO.save/load 与预期 FP16 存储一致；公共 TorchScript 导出最大误差 A/B 均为 9.16e-5 |
| 代码质量                                | 完整 Ruff F/I/D/UP/RUF/FA、Ruff format、固定版本 Prettier、git diff --check                                   |

注意：378/564 是公共 `.load(yolo11n.pt)` 的实际计数，不是旧报告中人为重映射检测头得到的 471/563。
本轮没有引入权重重映射函数；三组均采用相同流程，不能混用两个计数宣称更完整的预训练。

| 模型          |      参数 | 640 THOP GFLOPs | CPU 推理中位数 ms |
| ------------- | --------: | --------------: | ----------------: |
| Fusion 原基线 | 2,704,345 |         12.3583 |            177.13 |
| A：Lifting    | 2,704,345 |         12.3583 |            176.03 |
| B：Coupling   | 2,704,345 |         12.5156 |            179.95 |

THOP 在当前版本计入了 bmm，B 比基线增加约 0.1573 GFLOPs，与三次矩阵乘法的手算一致；
仍不包含所有池化、归一化与逐元素操作成本，不能以 A 的相同 GFLOPs 宣称零开销。
延迟在一个进程内交错测量，batch=1、640×640、fused TorchScript、3 轮预热、15 轮旋转顺序采样；
不包含图像预处理与 NMS。约 1 ms 的差别不足以宣称 A 更快，也不能据 CPU 时间推算 GPU FPS。

复现文件位于仓库忽略目录 `.worktrees/_validation_fusion_20261204/`：
`verify.py`（改编自已有 P2 验证脚本）、`public.py`、`benchmark.py`、
`baseline.json`、`lifting.json`、`coupling.json`、`benchmark.json`、`public-lifting.json`、`public-coupling.json`。
这些是本次本地验证工件，不是新增永久测试套件，也不是训练精度结果。

## 12. 使用入口与改动文件

在对应工作树中运行，并沿用原 Fusion 的数据和训练参数：

```python
from ultralytics import YOLO

# Concat-Lifting-20261204 工作树
model = YOLO("ultralytics/cfg/models/11/yolo11n-visdrone-p2-concat-lifting.yaml").load("yolo11n.pt")
# Concat-Coupling-20261204 工作树改用 yolo11n-visdrone-p2-concat-coupling.yaml
# 然后调用 model.train，传入与原 Fusion 完全相同的数据路径、seed、imgsz、epoch、batch 等参数。
```

每个分支只改变以下三个已有文件的归属内容：

1. `ultralytics/nn/modules/conv.py`：替换 `_forward_exchange`，A 的 Python 净增 3 行，B 净增 9 行。
2. 将原 `yolo11n-visdrone-p2-concat-fusion.yaml` **重命名**为该分支的 lifting/coupling YAML，模型图不变。
   单独命名便于训练日志标识版本，没有保留重复 YAML。
3. `VISDRONE_CONCAT_FUSION_20261203.md`：检索、审查、结构分析、公式、验证与全部旧分支快照。

Checkpoint 必须配合生成它的代码分支使用；同名 Concat 类在两个实验分支中的算法不同，`.pt` 不独立携带 Python 源码。
优先训练 A，再独立测试 B；这只是基于成本与约束的实验顺序，不是已知精度排名。

## 13. 2026-12-06 集成方案与分阶段验证

集成工作树分支为 `codex/concat-coupling-visdrone-20261206`，从 `origin/main` 创建后合入实际基线
`Concat-Coupling-20261204@810668085dc3`，合并提交为 `05b957061`。原始基线 YAML 保留作对照，最终模型另用
`yolo11n-visdrone-p2-concat-coupling-dysample.yaml`。

### 核心机制与张量路径

核心 YAML 的 P3 conservative Concat 位于层 15，P2 双向 exchange 位于层 24，P2 C3k2 位于层 25，Detect 位于层 26。
输入仍是 P3 上采样语义与 Backbone P2 横向特征，输出检测层仍为 P2/P3/P4/P5，stride 为 `[4, 8, 16, 32]`。

`Concat._forward_conservative` 用 P2 横向特征计算局部权重，对 P3 粗尺度邻域重组，并减去每个 2×2 单元内的更新均值。
该节点保留其语义输入的单元均值，初始化增益为零。`Concat._forward_exchange` 则对 P3 与 P2 做 2×2 平均池化，按空间中心化的
通道向量建立非负交叉通道关联，再用关联矩阵及其转置产生等量异号更新。更新由 P2 单元内细节活动调节，并在单元内广播，
因此交换前的两路单元内细节保留；两源与全部通道的合计值在每个粗网格位置守恒，单个通道值不守恒。矩阵运算和更新均留在
自动求导图中。集成没有改写这个函数、交换率或 P2 层连接。

### 候选取舍

| 候选                                           | 实际改动和作用                                                                                             | 与核心机制的关系及现有证据                                                                                                                                                                       | 本次处理                                             |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------- |
| `Concat-Coupling-20261204`                     | P3 零单元均值的语义重组，加上 P2 粗尺度双源交叉通道守恒交换                                                | 代码同时保留两路特征及其梯度，供 P2/P3 细节检测头使用                                                                                                                                            | 作为集成基线，原 YAML 保留                           |
| `C3k2-20261202`                                | 在现有 C3k2 中加入 `paired_response`，每个 Bottleneck 计算 `0.5 * (f(a+b) - f(a-b))`，试图强化旁路条件响应 | 输入尺寸和输出通道兼容。此运算发生在 `cv1` 投影和通道切分之后，切分不再对应 Concat 的两个原始来源；旁路 `a,b` 仍保留。它会改变耦合特征的后续梯度和 BN 统计，是否有利需用核心基线上的单项消融确认 | 保留为待验证候选，默认配置不启用                     |
| `SPPF-DySample-P3-20261201` 中的 DySample      | 用学习偏移和双线性取样替代 P3 路最近邻上采样                                                               | 形状、通道和层索引都兼容。原始分支输出可能改变 2×2 粗均值，直接接入会改变 P3 conservative 所保护的基准均值                                                                                       | 适配后纳入，动态细节按单元去均值并加回最近邻基准     |
| `SPPF-DySample-P3-20261201` 中的 distinct SPPF | 在嵌套池化尺度中逐次选择尚未用过的最大值                                                                   | 不与 P2 exchange 发生结构冲突，但会通过 `unfold` 改写 P5 池化来源，并增加临时窗口张量。既有训练同时启用了 distinct SPPF 和 DySample，没有隔离单项成本与效果                                      | 暂不纳入，待单独测量准确率、显存和速度               |
| FYH 外部 UGS 适配                              | 修改回归支持点、定位交叉熵、熵项、特征扰动细化、Detect 回归 bias 和解码                                    | 它不是 YAML 层。外部适配器自行运行模型、分配目标、计算 loss 和 decode；接入当前公开训练/验证路径需同时修改 `DetectionModel`、Detect 解码和 `v8DetectionLoss`，不能仅靠复用 Concat 输出解决       | 暂不移植，保留独立候选，待架构选定后做损失与解码消融 |

DySample 的适配输出为 `nearest(x) + sampled - nearest(avg_pool(sampled))`。这样每个 2×2 输出单元保留原 P3 输入均值，
动态取样只改变单元内细节，后续 P3 conservative 仍满足其原来的粗均值条件。P2 exchange 仍收到两个 64 通道、同空间尺寸的输入，
无层索引变化，也没有在 Concat 前后 detach 或绕开 exchange。该适配改变了 DySample 的低频输出，后续实验要单独记录这一实现定义。

### 候选实验记录

现有记录都不是核心交换机制上的组合实验，不能用来宣称最终组合的 mAP 改善。

- C3k2 分支用普通 P2 Concat、`pretrained=false`、350 epoch scratch 训练，完成 350/350 epoch。GPU1 test-dev 记录为 mAP50 `0.300337`、mAP50-95 `0.166283`。模型同时加入 P2 和 paired response，没有 paired-response 单项或 Concat-Coupling 组合结果。
- SPPF-DySample-P3 记录用 350 epoch scratch，完成 342 epoch，最佳 epoch 为 279；val mAP50 `0.33529`、mAP50-95 `0.18696`，test mAP50 `0.27443`、mAP50-95 `0.15146`。该配置包含 distinct SPPF、DySample 和 P3/P4/P5 检测头，没有 P2 exchange。
- FYH UGS 记录用标准 `yolo11n.yaml`、`pretrained=false`、350 epoch scratch，最佳 epoch 为 311；val mAP50 `0.33525`、mAP50-95 `0.18812`，test mAP50 `0.27400`、mAP50-95 `0.15011`。它没有当前四尺度 Concat-Coupling 检测头。
- Concat-Coupling 原报告包含构图、数值不变量、梯度、CPU BF16、导出和成本检查，没有该核心 YAML 的完整 VisDrone 训练精度记录。

### 本分支实际验证

运行环境为 Python 3.10、PyTorch 2.5.1+cu118，`torch.cuda.is_available()` 为 `False`，NVIDIA 驱动不可用。

| 阶段           | 检查                                                                         | 结果                                                                                                                                                                                 |
| -------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 原始基线       | `DetectionModel` 构图、stride、合成单目标 `v8DetectionLoss`、反传和 SGD 更新 | 构建通过，stride `[4,8,16,32]`；box/cls/dfl loss 为 `6.06215/5.63158/4.20976`；P2 exchange 输出梯度范数 `0.33265`，有限                                                              |
| DySample 单元  | 输出形状、2×2 均值、offset 反传                                              | `[2,8,8,10] → [2,8,16,20]`；FP32 最大单元均值误差 `2.38e-7`；offset 梯度有限且非零                                                                                                   |
| 集成模型       | 构图、真实检测 criterion、反传、SGD 更新、推理和关键连接                     | stride `[4,8,16,32]`；loss 为 `6.14147/5.72934/4.34419`；DySample/P3 conservative/P2 exchange 输出依次为 `[1,128,16,16]`、`[1,256,16,16]`、`[1,128,32,32]`，三个节点梯度均有限且非零 |
| 均值与交换路径 | P3 conservative 均值、P2 exchange 单元细节和两源总通量                       | P3 单元均值误差 `0`；P2 原路细节误差 `2.38e-7`；两源全通道总通量误差 `7.15e-7`                                                                                                       |
| 推理与混合精度 | 128×128 CPU 推理、CPU BF16 autocast                                          | 推理输出 `[1,14,1360]`；检测特征为 P2 `[1,64,32,32]`、P3 `[1,64,16,16]`、P4 `[1,128,8,8]`、P5 `[1,256,4,4]`；BF16 输出有限                                                           |
| 模型容量       | 参数计数                                                                     | 核心基线 `2,704,345`；集成版 `2,708,473`，DySample 增加 `4,128` 个参数                                                                                                               |

合成 criterion/SGD 检查只验证训练路径和梯度，不代表真实训练指标。当前没有核心基线、DySample 单项和组合版的同协议 mAP、GPU 显存或速度数据，也没有完成全量训练。短训练参数与根 `AGENTS.md` 的默认值不同，已按该文件要求请求确认；未确认前不启动训练。

### 文件与复现入口

集成修改位于 `ultralytics/nn/modules/conv.py`、`ultralytics/nn/modules/__init__.py`、`ultralytics/nn/tasks.py` 和新的集成 YAML。
YOLO11n 训练记录回调 `ultralytics/utils/callbacks/yolo11n_log.py` 及 `callbacks/base.py` 注册也带入新分支，继续向
`/root/home/2112406148/ultralytics/my_logs/<branch>_<YYYYMMDD>.txt` 追加完整启动参数、优化器组、每 10 epoch 指标和最佳权重。
`docs/en/reference/nn/modules/conv.md` 与生成的 callback API reference、`mkdocs.yml` 导航同步更新。

完整 VisDrone 训练沿用 2026-11-20 配置，在本集成 worktree 根目录运行。模型参数指向 YAML，因此 `pretrained` 必须给出权重路径，
布尔值 `True` 不会自动加载 YOLO11n checkpoint：

```bash
yolo detect train \
    model=ultralytics/cfg/models/11/yolo11n-visdrone-p2-concat-coupling-dysample.yaml \
    data=/root/home/2112406148/FYH/training_20261124_gpu1/data/VisDrone.yaml \
    epochs=150 patience=0 batch=16 imgsz=640 device=0 workers=8 \
    pretrained=/root/home/2112406148/ultralytics/weights/yolo11n.pt cls_remap=True optimizer=auto seed=0 deterministic=True \
    close_mosaic=10 amp=True max_det=902 \
    project=runs/visdrone_concat_coupling_dysample_150e_b16_seed0 \
    name=seed0 exist_ok=False
```

训练后的 val 复现命令：

```bash
yolo detect val \
    model=runs/visdrone_concat_coupling_dysample_150e_b16_seed0/seed0/weights/best.pt \
    data=/root/home/2112406148/FYH/training_20261124_gpu1/data/VisDrone.yaml \
    split=val imgsz=640 batch=16 device=0 conf=0.001 iou=0.7 max_det=902 rect=True
```

后续消融先以同一 checkpoint 来源和训练参数比较核心 YAML 与 `+DySample`，再单独接入 `paired_response`，随后隔离 distinct SPPF。
UGS 应在前述网络结构确定后作为独立 loss/decode 因子评估。每项至少使用相同的三个 seed，并报告 mAP50、mAP50-95、每类 AP、
小目标召回、显存峰值和 640×640 batch=1 的推理耗时；本轮没有这些组合精度结论。

## 14. C3k2 paired-response 消融分支

分支为 `codex/concat-coupling-c3k2-ablation-20261206`，以 `codex/concat-coupling-visdrone-20261206` 的已验证集成为基础。
新增模型 YAML `yolo11n-visdrone-p2-concat-coupling-dysample-paired-response.yaml` 只在第 25 层 P2 C3k2 开启
`paired_response=True`；P2 exchange、DySample、P3 conservative、其他 C3k2 和 Detect 连接保持相同。

该消融复用 `C3k2-20261202` 的原始 paired-response 算法，比较它放在 Concat-Coupling 后的增量效果。C3k2 的 `cv1` 先混合
128 个 P2 输入通道再拆成两个 32 通道隐藏分支，因此隐藏分支不等同于 exchange 输出中的 64 通道 P3、P2 来源组。
此配置检验的是耦合特征上的 paired response，不宣称来源对齐。若该消融有效，再单独开发来源感知投影版本，避免把两种改动合并成一个因素。

运行消融时，以 `yolo11n-visdrone-p2-concat-coupling-dysample.yaml` 为对照，只替换 `model` 路径，并保持数据、权重来源、超参数和
随机种子一致。paired-response 路径将正负输入沿 batch 合并后送入 Bottleneck，共用参数与一次 BN 更新；参数量不变，P2 Bottleneck 的
计算和激活内存会增加。

本分支验证环境为 Python 3.10、PyTorch 2.5.1+cu118，CUDA 不可用。

| 检查       | 结果                                                                                                                                 |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| 配置与权重 | 两个 YAML 均通过解析与构建；集成版 state_dict 严格加载到消融版，所有键匹配                                                           |
| 输出尺度   | stride `[4, 8, 16, 32]`；128×128 推理输出 `[1, 14, 1360]`                                                                            |
| 训练路径   | seed 0 合成单目标 `v8DetectionLoss`、反传及一次 SGD 更新通过；P2 exchange 输出梯度范数 `0.33986`，P2 C3k2 输出投影梯度范数 `3.13344` |
| 模型容量   | 消融版与集成版均为 `2,708,473` 参数                                                                                                  |
| 静态检查   | Ruff、Ruff format、Python 编译、YAML 解析、参考文档生成和 `git diff --check` 通过                                                    |

这些结果验证结构和梯度路径，没有实际数据训练、mAP、GPU 显存或速度结论。
