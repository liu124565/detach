# PCB 缺陷检测推理预测指标表

统计对象：DeepPCB 验证集  
验证集图片数：301 张  
推理模型：`runs/DeepPcbDetach_yolov8x/weights/best.pt`  
置信度阈值：0.65  
推理设备：NVIDIA GeForce RTX 4050 Laptop GPU

## 综合指标

| 指标 | 数值 |
|---|---:|
| 模型权重 | `best.pt` |
| 数据集 | DeepPCB Val |
| 验证图片数 | 301 |
| 推理设备 | CUDA / RTX 4050 Laptop GPU |
| 置信度阈值 | 0.65 |
| 平均推理耗时 | 53.83 ms / image |
| 中位推理耗时 | 51.86 ms / image |
| 最快推理耗时 | 46.56 ms / image |
| 最慢推理耗时 | 127.71 ms / image |
| 推理速度 | 18.58 FPS |
| 检测到目标图片数 | 197 |
| 检测图片占比 | 65.45% |
| 预测框总数 | 857 |

## 检测精度指标

以下指标来自训练结果文件 `runs/DeepPcbDetach_yolov8x/results.csv` 的最终轮验证结果。

| 指标 | 数值 |
|---|---:|
| Precision | 0.8302 |
| Recall | 0.8196 |
| mAP@0.5 | 0.9077 |
| mAP@0.5:0.95 | 0.5815 |

## 各类别预测框数量

| 类别 ID | 英文标签 | 中文含义 | 预测框数 |
|---:|---|---|---:|
| 0 | missing_hole | 漏孔 | 146 |
| 1 | mouse_bite | 鼠咬 | 73 |
| 2 | open_circuit | 开路 | 116 |
| 3 | short | 短路 | 85 |
| 4 | spur | 毛刺 | 102 |
| 5 | spurious_copper | 余铜 | 335 |

## 说明

推理速度为端到端单张图片预测耗时统计，包含模型推理与结果解析时间。  
FPS 按平均推理耗时换算，计算方式为：

```text
FPS = 1000 / 平均推理耗时(ms)
```

