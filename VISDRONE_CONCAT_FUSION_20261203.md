# Concat-20261116 与 Concat-20261202 融合分支

## 结论

两种机制可以放在同一模型中，但不应在同一个 `Concat` 调用中直接叠加：

- `Concat-20261116` 的 conservative 重组允许语义分支和横向分支通道数不同，并对语义分支做局部重组；
- `Concat-20261202` 的 exchange 需要两个输入具有完全相同的 `BCHW` 形状，并对两路做等量反向的粗粒度交换。

因此本分支采用互补位置：原 P3 融合使用 conservative，新增 P2 融合使用 exchange。两种机制都仍由原有 `Concat` owner 承担，没有新增模块类。

## 模型连接

```text
P3 融合：上采样语义 + Backbone P3
       -> conservative 局部重组
       -> C3k2 -> 原 P3 检测层

P2 融合：P3 上采样 + Backbone 原生 P2
       -> exchange 粗粒度均值交换
       -> C3k2 -> 新 P2 检测层
```

配置文件为 `ultralytics/cfg/models/11/yolo11n-visdrone-p2-concat-fusion.yaml`。

输入为 `640x640` 时，检测头输出 P2/P3/P4/P5 四个尺度，预测张量形状为 `1x14x34000`（10 类）。两个机制均无新增卷积参数；conservative 路径增加一个零初始化 `transport_gain` 标量，exchange 路径无可学习参数。

## 验证

- 模型构建成功，参数量为 2,704,345；
- `128x192`、`384x640`、`640x640` 前向成功；
- P3 conservative 和 P2 exchange 的独立梯度反传成功；
- 默认 `Concat(1)` 仍与 `torch.cat(..., dim=1)` 逐元素一致；
- `git diff --check` 和 Python 编译检查通过。

尚未进行 VisDrone 全量训练，因此该分支不宣称 mAP 提升。
