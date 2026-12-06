# IE7615 Milestone 2 — 混合网格与随机摆放

主文件：Milestone2_YOLO_Quick_Demo.ipynb，保留课堂的 YOLO → train → val → result.boxes 流程和实际运行输出。检测框是物体框，不是整个图片块。

## 本次布局

全部画布为 640×640。各集合严格采用同样比例：

| 布局 | 比例 | 每图目标 | 训练 | 验证 | 测试 |
|---|---:|---:|---:|---:|---:|
| 2×2 网格 | 20% | 4 | 80 | 20 | 20 |
| 2×3 网格 | 15% | 6 | 60 | 15 | 15 |
| 3×3 网格 | 15% | 9 | 60 | 15 | 15 |
| 随机大小、随机位置 | 50% | 3–9 | 200 | 50 | 50 |

共 600 张，训练/验证/测试分别含 2399/592/596 个目标。每图类别不重复；各类在每个 split 的实例数最多相差 1。
随机摆放保留整张来源图片及背景，并非抠图；图片块不重叠、不裁切目标。画布使用随机中性灰色。
原图保持长宽比，2×3 的正方形图片在矩形单元格内居中。随机布局采用有限次数拒绝采样，必要时缩小尺寸重试，不退回网格。

原始图片划分与旧版完全相同。旧版完整提交包在 archive/grid2x2/；新模型从课堂 COCO 权重重新训练。
测试图和分辨率已变，不能直接把新旧分数视作受控的性能提升实验。

## 交付物

- Milestone2_Submission.zip：最新交付包，排除环境、标注模型缓存和旧版运行。
- Milestone2_YOLO_Quick_Demo.ipynb：已执行的混合训练 Notebook。
- dataset/：图片、YOLO 标签、来源 manifest、四种布局的独立测试列表和 YAML。
- runs/mixed_yolov8n/weights/best.pt：新模型；实际路径见 trained_run.json。
- metrics.json：整体验证/测试指标；layout_metrics.json：四种测试布局的独立指标。
- detection_summary.json：整体及分布局 TP/FP/FN、全部目标匹配且无额外框的图片数。
- test_predictions.json / .csv：全部测试预测 ID、置信度、像素框。
- predictions/：100 张测试图可视化；prediction_examples.jpg：每种布局前两张示例。
- submission_100.zip：100 张混合测试图、标签及 layouts.json。
- output/pdf/Milestone2_Report.pdf：更新后的方法、结果、分布局评估和局限性。

## 使用

从本目录 PowerShell 执行：

```powershell
.\.venv\Scripts\python.exe detect.py dataset/images/test/test_0000.jpg
.\.venv\Scripts\python.exe detect.py "C:\path\to\image.jpg"
```

输出 class_index、object_id、name、confidence、xyxy=[x1,y1,x2,y2]。原点为图片左上角，x 向右、y 向下，单位为原输入图的像素。结果 JPEG/JSON 写入 predictions/，推理不读取真值标签。

Notebook 选择本项目 .venv/Scripts/python.exe。默认仅复用同时匹配 mixed_layout_v1 和当前数据 manifest 哈希的模型，避免使用旧版权重。RETRAIN=True 会创建新运行，后续评估跟随新模型。

## 标注和隔离

20 类 ID/名称见 class_map.csv/json。原图只读，位于上一级 images/。
排除字节重复文件；OBJ002 的 srcXX 变体按来源组 6/2/2 划分。训练/验证/测试来源池为 1400/306/310，没有哈希或已知来源组交叉。其他类按文件划分，未知关联照片仍可能相似。

沿用原有 Grounding DINO 候选框和视觉修正：此前检查全部 312 张初始测试来源、54 张异常候选，以及 100 张停车标志来源；修正 21 个框并排除 2 张非停车标志图片。记录在 annotation_overrides.json 和 annotation_review_log.json。本次未根据 YOLO 测试结果修改标签。这是自动标注加视觉复核，不是全部人工精确标注；背景物体不作为额外目标。

源框 (a,b,c,d)，缩放 s=图片块边长/224，粘贴原点 (x,y)，目标框为 (s*a+x,s*b+y,s*c+x,s*d+y)。YOLO 中心和宽高除以 640。manifest 保存原始框、缩放、图片块位置、目标框和布局。

```powershell
.\.venv\Scripts\python.exe prepare_dataset.py
.\.venv\Scripts\python.exe verify_dataset.py
```

验证数量、布局比例、每图目标数、类别平衡、边界、框变换、不重叠和来源隔离。

## 训练和评估

本次完成 50 epochs。整体测试 mAP50=0.9676，mAP50–95=0.9021；随机子集 mAP50=0.9641。
固定推理阈值下，596 个目标正确匹配 573 个，漏检 23 个，误检/多余框 33 个；62/100 张图全部目标匹配且无额外框。

YOLOv8n，COCO 初始化，最多 50 epochs、640 pixels、batch 16、patience 15、seed 7615、workers 0，保留 Ultralytics 默认增强。仅验证集选择最佳模型。
测试集整体和四种布局子集按预设方案评估，不调整阈值或模型。子集 mAP 不是整体 mAP 的简单平均。
mAP 使用 conf=0.001；实际检测固定 conf=0.25、NMS iou=0.7。错误统计按置信度排序，同类 IoU≥0.5 一对一匹配，不再假定每图四个目标。
自动标签误差、重复来源、背景和微小目标影响性能。自然场景及互相遮挡的物体未经验证。

## 复现与迁移

本机 .venv 通过 course_environment.pth 只读借用相邻 milestone2/.venv 的 CUDA PyTorch/Ultralytics，新安装包位于本项目。此环境不能直接复制到另一台机器。
迁移时创建 Python 3.12 环境，安装 requirements.txt 和适合显卡的 CUDA PyTorch。实际版本在 environment_lock.txt。
已有标注不需要重新下载标注模型。生成数据需要原始 images/；迁移后重新生成或更新 YAML 的 path。trained_run.json 使用项目相对路径。
也可显式指定 --weights runs/mixed_yolov8n/weights/best.pt。

执行 Notebook：execute_notebook.py；从保存预测绘图：render_saved_predictions.py；报告：make_report.py；打包：build_submission.py。
数据准备基于旧项目改写；模型调用沿用 Lecture 3。
参考：https://docs.ultralytics.com/models/yolov8/ 和 https://huggingface.co/docs/transformers/model_doc/grounding-dino 。
尚未上传课程平台或共享文件夹，ZIP 可由你提交。
