import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tqdm import tqdm
import os
import json
import warnings
warnings.filterwarnings('ignore')

# -------------------- 1. GPU配置 --------------------
# 检测可用GPU数量
NUM_GPUS = torch.cuda.device_count()
print(f"检测到 GPU 数量: {NUM_GPUS}")

if NUM_GPUS >= 2:
    DEVICE = torch.device('cuda')
    print(f"使用多卡模式: {torch.cuda.get_device_name(0)} + {torch.cuda.get_device_name(1)}")
    # 多卡时增大 batch_size（每个GPU处理一部分）
    BATCH_SIZE_PER_GPU = 256
    BATCH_SIZE = BATCH_SIZE_PER_GPU * NUM_GPUS
    print(f"Batch Size: {BATCH_SIZE} (每个GPU: {BATCH_SIZE_PER_GPU})")
else:
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 256
    print(f"使用设备: {DEVICE}")

# -------------------- 2. 数据路径配置 --------------------
DATA_DIR = '/kaggle/input/cicids2017'  # CICIDS2017数据集路径
EPOCHS = 20
LR = 1e-3
TEST_SIZE = 0.2
RANDOM_STATE = 42

print(f"Batch Size 总计: {BATCH_SIZE}")

# -------------------- 2. 加载CICIDS2017数据 --------------------
print("正在加载数据...")

# CICIDS2017 包含多个日期的文件
csv_files = [
    'Monday-WorkingHours.pcap_ISCX.csv',
    'Tuesday-WorkingHours.pcap_ISCX.csv',
    'Wednesday-workingHours.pcap_ISCX.csv',
    'Thursday-WorkingHours-WebAttacks-1.pcap_ISCX.csv',
    'Thursday-WorkingHours-WebAttacks-2.pcap_ISCX.csv',
    'Friday-WorkingHours-Morning.pcap_ISCX.csv',
    'Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv',
    'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
]

dfs = []
for csv_file in csv_files:
    file_path = os.path.join(DATA_DIR, csv_file)
    if os.path.exists(file_path):
        try:
            df = pd.read_csv(file_path, low_memory=False)
            dfs.append(df)
            print(f"✓ 加载 {csv_file}: {len(df)} 条记录")
        except Exception as e:
            print(f"✗ 加载失败 {csv_file}: {e}")

if not dfs:
    raise FileNotFoundError("未找到任何CICIDS2017数据文件")

# 合并所有数据
data = pd.concat(dfs, ignore_index=True)
print(f"\n✓ 总数据量: {len(data)} 条记录")
print(f"✓ 特征数量: {data.shape[1]}")

# -------------------- 3. 数据预处理 --------------------
print("\n正在进行数据预处理...")

# 删除标签为NaN的行
data = data.dropna(subset=['Label'])
print(f"删除空标签后: {len(data)} 条")

# 查看标签分布
print("\n原始标签分布:")
print(data['Label'].value_counts())

# 标签编码
label_encoder = LabelEncoder()
data['Label'] = label_encoder.fit_transform(data['Label'])
print(f"\n标签类别数: {len(label_encoder.classes_)}")
print(f"标签映射: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

# 分离特征和标签
y = data['Label'].values
X = data.drop(columns=['Label'])

# 删除非数值列（如IP地址等）
non_numeric_cols = X.select_dtypes(include=['object']).columns.tolist()
if non_numeric_cols:
    print(f"\n删除非数值列: {non_numeric_cols}")
    X = X.drop(columns=non_numeric_cols)

# 处理无穷值
X = X.replace([np.inf, -np.inf], np.nan)

# 用中位数填充缺失值
print(f"缺失值数量: {X.isna().sum().sum()}")
X = X.fillna(X.median())

# 确保所有列都是数值类型
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(0)

print(f"最终特征数量: {X.shape[1]}")

# -------------------- 4. 特征标准化 --------------------
print("\n正在进行特征标准化...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"标准化后特征形状: {X_scaled.shape}")

# -------------------- 5. 划分训练集和验证集 --------------------
print("\n正在划分数据集...")
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"训练集: {len(X_train)} 条")
print(f"验证集: {len(X_val)} 条")

# -------------------- 6. 自定义Dataset --------------------
class CICIDS2017Dataset(Dataset):
    def __init__(self, features, labels):
        """
        features: numpy数组，形状为 (n_samples, n_features)
        labels: numpy数组，形状为 (n_samples,)
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# 创建数据集
train_dataset = CICIDS2017Dataset(X_train, y_train)
val_dataset = CICIDS2017Dataset(X_val, y_val)

# 创建DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

# -------------------- 7. 模型构建（多层感知机MLP） --------------------
print("\n正在构建模型...")

num_features = X_scaled.shape[1]
num_classes = len(label_encoder.classes_)

class MLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLPClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)

model = MLPClassifier(num_features, num_classes)

# -------------------- 7.1 多卡并行支持 --------------------
if NUM_GPUS >= 2:
    print(f"\n启用 DataParallel，使用 {NUM_GPUS} 张 GPU")
    model = nn.DataParallel(model)

model = model.to(DEVICE)
print(model)

# 计算类别权重（处理不平衡）
class_counts = pd.Series(y_train).value_counts().sort_index()
class_weights = 1.0 / class_counts.values
class_weights = torch.FloatTensor(class_weights / class_weights.sum() * num_classes).to(DEVICE)
print(f"\n类别权重: {class_weights}")

# 损失函数与优化器
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LR)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

# -------------------- 8. 训练函数 --------------------
def train_one_epoch(loader, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(loader, desc=f'Epoch {epoch+1}/{EPOCHS} [训练]')
    for features, labels in progress_bar:
        features = features.to(DEVICE)
        labels = labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(features)
        
        # DataParallel 输出是 (batch_size, num_classes)，labels 需要匹配
        loss = criterion(outputs, labels)
        
        loss.backward()
        optimizer.step()
        
        # 多卡训练时 loss 是平均值，需要乘回 batch 大小
        batch_size = features.size(0)
        total_loss += loss.item() * batch_size * (NUM_GPUS if NUM_GPUS >= 2 else 1)
        
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        
        progress_bar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Acc': f'{correct/total:.4f}'
        })
    
    return total_loss / total, correct / total

def validate(loader):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    # 用于计算各类别指标
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        progress_bar = tqdm(loader, desc='验证中')
        for features, labels in progress_bar:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            
            outputs = model(features)
            loss = criterion(outputs, labels)
            
            # 多卡训练时 loss 是平均值，需要乘回 batch 大小
            batch_size = features.size(0)
            total_loss += loss.item() * batch_size * (NUM_GPUS if NUM_GPUS >= 2 else 1)
            
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            progress_bar.set_postfix({
                'Acc': f'{correct/total:.4f}'
            })
    
    # 计算混淆矩阵和分类报告
    from sklearn.metrics import classification_report, confusion_matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    return total_loss / total, correct / total, cm

# -------------------- 9. 开始训练 --------------------
print("\n" + "="*50)
print("开始训练")
print("="*50)

best_acc = 0
train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")
    print("-" * 30)
    
    train_loss, train_acc = train_one_epoch(train_loader, epoch)
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
    val_loss, val_acc, cm = validate(val_loader)
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    
    scheduler.step()
    
    print(f"训练 Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
    print(f"验证 Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
    print(f"当前学习率: {optimizer.param_groups[0]['lr']:.6f}")
    
    # 打印验证集混淆矩阵（每5个epoch）
    if (epoch + 1) % 5 == 0:
        print("\n验证集混淆矩阵:")
        print(cm)
    
    if val_acc > best_acc:
        best_acc = val_acc
        # 保存模型（处理 DataParallel 的 module. 前缀）
        model_state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
        torch.save({
            'model_state_dict': model_state,
            'label_encoder_classes': label_encoder.classes_,
            'scaler_mean': scaler.mean_,
            'scaler_scale': scaler.scale_,
            'num_features': num_features,
            'num_classes': num_classes
        }, 'best_model.pth')
        print(f"✓ 保存最佳模型 (验证准确率: {best_acc:.4f})")

print(f"\n最佳验证准确率: {best_acc:.4f}")

# -------------------- 10. 最终评估 --------------------
print("\n" + "="*50)
print("最终评估")
print("="*50)

# 加载最佳模型
checkpoint = torch.load('best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

all_preds, all_labels = [], []
with torch.no_grad():
    for features, labels in val_loader:
        features = features.to(DEVICE)
        outputs = model(features)
        _, predicted = torch.max(outputs, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.numpy())

from sklearn.metrics import classification_report, accuracy_score, f1_score

print(f"\n准确率 (Accuracy): {accuracy_score(all_labels, all_preds):.4f}")
print(f"加权F1 (Weighted F1): {f1_score(all_labels, all_preds, average='weighted'):.4f}")
print(f"宏平均F1 (Macro F1): {f1_score(all_labels, all_preds, average='macro'):.4f}")

print("\n分类报告:")
print(classification_report(
    all_labels, 
    all_preds, 
    target_names=label_encoder.classes_,
    digits=4
))

# -------------------- 11. 数据统计 --------------------
print("\n" + "="*50)
print("数据统计")
print("="*50)
print(f"原始数据总量: {len(data)} 条")
print(f"特征数量: {num_features}")
print(f"类别数量: {num_classes}")
print(f"GPU数量: {NUM_GPUS}")
print(f"\n训练集: {len(X_train)} 条")
print(f"验证集: {len(X_val)} 条")
print(f"\n各类别训练样本数:")
for i, cls in enumerate(label_encoder.classes_):
    count = sum(y_train == i)
    print(f"  {cls}: {count} ({count/len(y_train)*100:.2f}%)")

# -------------------- 12. 保存模型和信息 --------------------
print("\n" + "="*50)
print("保存模型")
print("="*50)

# 保存完整模型信息
model_info = {
    'num_features': num_features,
    'num_classes': num_classes,
    'classes': label_encoder.classes_.tolist(),
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_scale': scaler.scale_.tolist(),
    'best_accuracy': best_acc,
    'num_gpus': NUM_GPUS
}

with open('model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)

print("✓ 模型信息已保存: model_info.json")
print("✓ 最佳模型已保存: best_model.pth")

# 如果有测试集，进行预测
print("\n" + "="*50)
print("如需对新数据预测，请加载 model_info.json 和 best_model.pth")
print("="*50)