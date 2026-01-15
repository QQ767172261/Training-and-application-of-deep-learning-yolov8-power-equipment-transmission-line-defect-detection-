
深度学习 yolov8电力设备输电线缺陷检测数据集的训练及应用  通过训练出的权重 推理识别检测输电线路缺陷数据集中的（绝缘子、绝缘子掉串、绝缘子破损、绝缘子闪络、防震锤、防震锤缺陷、鸟巢）
@[toc]

 绝缘子、绝缘子掉串、绝缘子破损、绝缘子闪络、防震锤、防震锤缺陷、鸟巢 标注：insulator, insulator_stringdrop, insulator_breakage, insulator_flashover, damper, damper_defect, nest

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/94c924a65d4948a5aac5fcfbb64efff0.png)


电力缺陷检测数据集共7972多张，2.6G，yolo格式（图片和标注好的txt文件），已划分为训练集，验证集，测试集，比例为7:2:1 绝缘子、绝缘子掉串、绝缘子破损、绝缘子闪络、防震锤、防震锤缺陷、鸟巢 标注：insulator, insulator_stringdrop, insulator_breakage, insulator_flashover, damper, damper_defect, nest![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/05b8e28ed7fa48dd9a62d9a789d8502a.png)

1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9b2b2047481e4033b573a51e8acf825f.png)







# 电力缺陷检测数据集 YOLOv8 训练与部署完整指南

## 一、环境搭建

### 1. 安装CUDA驱动
```bash
# 检查当前CUDA版本
nvidia-smi

# 如果需要安装特定版本（以Ubuntu为例）
sudo apt-get install cuda-12-1
```

### 2. 安装Anaconda
```bash
# 下载Anaconda安装包
curl -O https://repo.anaconda.com/archive/Anaconda3-2023.07-Linux-x86_64.sh

# 安装Anaconda
bash Anaconda3-2023.07-Linux-x86_64.sh

# 初始化conda环境
source ~/.bashrc
```

### 3. 创建Python虚拟环境
```bash
# 创建新环境
conda create -n power_defect python=3.9
conda activate power_defect

# 安装PyTorch和YOLOv8依赖
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python pycocotools matplotlib numpy pandas openpyxl
```

## 二、数据准备

### 1. 数据集结构
你的电力缺陷数据集已经划分好，应保持如下目录结构：
```
power_defect_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

### 2. 创建 data.yaml 文件
在项目根目录下创建 `data.yaml` 文件，内容如下：

```yaml
train: ./power_defect_dataset/images/train
val: ./power_defect_dataset/images/val
test: ./power_defect_dataset/images/test

nc: 7
names: ['insulator', 'insulator_stringdrop', 'insulator_breakage', 'insulator_flashover', 'damper', 'damper_defect', 'nest']
```

## 三、模型训练

### 1. 下载YOLOv8预训练权重
```bash
# 下载YOLOv8n模型（轻量级）
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

### 2. 训练脚本（Python代码）

```python
from ultralytics import YOLO
import datetime

# 加载预训练模型
model = YOLO('yolov8n.pt')

# 获取当前时间作为训练标识
current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# 开始训练
results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name=f'power_inspection_{current_time}',
    project='runs/power_inspection',
    pretrained=True,
    optimizer='AdamW',  # 使用AdamW优化器更适合小目标检测
    lr0=0.01,          # 初始学习率
    lrf=0.01,          # 最终学习率
    momentum=0.937,    # 动量参数
    weight_decay=0.0005,  # 权重衰减
    warmup_epochs=3,    # 预热期
    box=0.05,           # box损失权重
    cls=0.5,            # 分类损失权重
    dfl=1.5,            # DFL损失权重
    hsv_h=0.015,        # 色彩增强参数
    hsv_s=0.7, 
    hsv_v=0.4,
    degrees=0,          # 不使用旋转增强
    translate=0.1,      # 平移增强
    scale=0.5,          # 缩放增强
    shear=0,            # 剪切增强
    perspective=0.0001, # 透视变换
    flipud=0.5,         # 上下翻转
    fliplr=0.5,         # 左右翻转
    mosaic=1.0,         # 马赛克增强
    mixup=0.2,          # MixUp增强
    copy_paste=0.3,     # Copy-Paste增强
    close_mosaic=10,    # 关闭马赛克增强的epoch数
    verbose=True
)
```

## 四、模型验证

```python
# 加载最佳模型进行验证
best_model = YOLO('runs/power_inspection/power_inspection_20250630_100000/best.pt')  # 替换为你的实际路径

# 在验证集上评估模型性能
metrics = best_model.val()

# 打印主要指标
print(f"mAP@0.5-0.95: {metrics.box.map:.4f}")
print(f"mAP@0.5: {metrics.box.map50:.4f}")
print(f"Recall@max1: {metrics.box.recall[0]:.4f}")
print(f"Precision@max1: {metrics.box.precision[0]:.4f}")

# 可视化一些验证结果
results = best_model('power_defect_dataset/images/val/', stream=True)
for i, r in enumerate(results):
    if i < 5:  # 显示前5个验证结果
        r.plot()
        plt.show()
```

## 五、模型推理与测试

### 1. 单张图片推理：
```python
# 对单张图片进行推理
results = best_model('power_defect_dataset/images/val/example.jpg')

# 显示结果
results[0].plot()
plt.show()
```

### 2. 视频流实时检测：
```python
import cv2

# 打开视频文件或摄像头
cap = cv2.VideoCapture('video.mp4')  # 或使用0表示默认摄像头

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 对当前帧进行推理
    results = best_model(frame)
    
    # 绘制检测结果
    annotated_frame = results[0].plot()
    
    # 显示结果
    cv2.imshow('YOLOv8 Detection', annotated_frame)
    
    # 按'q'键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

## 六、电力缺陷检测系统开发建议

### 1. 系统设计思路
构建一个完整的电力缺陷检测系统，包括以下几个核心模块：

#### a. 图像采集模块
- 支持无人机航拍图像和视频输入
- 支持多种图像格式（JPG、PNG等）
- 支持RTSP流实时传输

#### b. 缺陷检测模块
- 使用训练好的YOLOv8模型进行推理
- 支持批量处理和实时检测
- 支持检测结果可视化

#### c. 结果分析模块
- 统计不同类型缺陷的数量
- 记录缺陷位置信息
- 提供缺陷严重程度评估

#### d. 报告生成模块
- 自动生成PDF格式的检测报告
- 包含检测统计图表
- 附带原始图像和标注结果

#### e. 数据管理系统
- 存储历史检测记录
- 支持数据查询和导出
- 用户权限管理

### 2. 系统实现示例（简化版）

```python
import os
import cv2
import pandas as pd
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

class PowerInspectionSystem:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.defect_types = ['insulator', 'insulator_stringdrop', 'insulator_breakage', 
                            'insulator_flashover', 'damper', 'damper_defect', 'nest']
        self.report_data = []
    
    def detect_defects(self, input_path, output_dir=None):
        """对图像或视频进行缺陷检测"""
        if os.path.isdir(input_path):
            # 处理目录中的所有图像
            self._process_image_folder(input_path, output_dir)
        elif input_path.lower().endswith(('.mp4', '.avi')):
            # 处理视频文件
            self._process_video(input_path, output_dir)
        else:
            # 处理单张图像
            self._process_single_image(input_path, output_dir)
    
    def _process_image_folder(self, folder_path, output_dir):
        """处理文件夹中的所有图像"""
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(folder_path, filename)
                self._process_single_image(image_path, output_dir)
    
    def _process_single_image(self, image_path, output_dir):
        """处理单张图像"""
        results = self.model(image_path)
        result = results[0]
        
        # 保存检测结果
        if output_dir:
            save_path = os.path.join(output_dir, os.path.basename(image_path))
            result.save(save_path)
        
        # 记录检测结果
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            self.report_data.append({
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'filename': os.path.basename(image_path),
                'defect_type': self.defect_types[int(cls)],
                'confidence': float(conf),
                'x_min': float(box[0]),
                'y_min': float(box[1]),
                'x_max': float(box[2]),
                'y_max': float(box[3])
            })
    
    def _process_video(self, video_path, output_dir):
        """处理视频文件"""
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # 每5帧处理一次
            if frame_count % 5 == 0:
                results = self.model(frame)
                result = results[0]
                
                # 保存检测结果
                if output_dir:
                    output_path = os.path.join(output_dir, f"frame_{frame_count}.jpg")
                    result.save(output_path)
                
                # 记录检测结果
                for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
                    self.report_data.append({
                        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'filename': f"frame_{frame_count}.jpg",
                        'defect_type': self.defect_types[int(cls)],
                        'confidence': float(conf),
                        'x_min': float(box[0]),
                        'y_min': float(box[1]),
                        'x_max': float(box[2]),
                        'y_max': float(box[3])
                    })
            
            frame_count += 1
        
        cap.release()
    
    def generate_report(self, report_path):
        """生成检测报告"""
        # 创建DataFrame
        df = pd.DataFrame(self.report_data)
        
        # 生成Excel报告
        excel_path = report_path.replace('.pdf', '.xlsx')
        df.to_excel(excel_path, index=False)
        
        # 生成PDF报告
        c = canvas.Canvas(report_path, pagesize=letter)
        width, height = letter
        
        # 标题
        c.setFont("Helvetica-Bold", 16)
        c.drawString(50, height - 50, "电力缺陷检测报告")
        
        # 日期
        c.setFont("Helvetica", 12)
        c.drawString(50, height - 70, f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 总览统计
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, height - 100, "缺陷统计:")
        
        # 统计每种缺陷数量
        defect_counts = df['defect_type'].value_counts()
        y_position = height - 120
        c.setFont("Helvetica", 12)
        for defect_type, count in defect_counts.items():
            c.drawString(70, y_position, f"{defect_type}: {count} 处")
            y_position -= 20
        
        # 添加详细列表
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_position - 20, "缺陷详情:")
        
        y_position -= 40
        c.setFont("Helvetica", 10)
        for _, row in df.iterrows():
            text = f"[{row['timestamp']}] 文件: {row['filename']} | 类型: {row['defect_type']} | 置信度: {row['confidence']:.2%}"
            if y_position < 50:
                c.showPage()
                y_position = height - 50
            c.drawString(70, y_position, text)
            y_position -= 15
        
        # 保存PDF
        c.save()
        
        return excel_path, report_path

# 使用示例
system = PowerInspectionSystem('runs/power_inspection/power_inspection_20250630_100000/best.pt')
system.detect_defects('test_images', 'output_results')
excel_report, pdf_report = system.generate_report('inspection_report.pdf')
print(f"检测完成，报告已生成：{excel_report}, {pdf_report}")
```








