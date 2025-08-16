# CosyVoice GPU安装指南

## 🎮 根据你的GPU选择正确的requirements文件

### 检查你的GPU型号

```bash
# 方法1: 使用nvidia-smi
nvidia-smi

# 方法2: 使用lspci
lspci | grep -i nvidia

# 方法3: 使用Python检查
python3 -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA')"
```

## 🔧 安装指令

### RTX 50系列 (5090, 5080, 5070 Ti等)
```bash
# 需要CUDA 12.8+, 驱动 >= 576.57
pip install -r requirements.txt

# 安装CosyVoice专用ttsfrd (必需)
pip install pretrained_models/CosyVoice-ttsfrd/ttsfrd-0.4.2-cp310-cp310-linux_x86_64.whl
pip install pretrained_models/CosyVoice-ttsfrd/ttsfrd_dependency-0.1-py3-none-any.whl
```
**支持的GPU：**
- RTX 5090, RTX 5080, RTX 5070 Ti
- 计算能力：SM 12.0 (Blackwell架构)

### RTX 30/40系列 (3060-3090, 4060-4090等) 
```bash  
# 使用CUDA 12.4兼容版本
pip install -r requirements-rtx30-40.txt

# 安装CosyVoice专用ttsfrd (必需)
pip install pretrained_models/CosyVoice-ttsfrd/ttsfrd-0.4.2-cp310-cp310-linux_x86_64.whl
pip install pretrained_models/CosyVoice-ttsfrd/ttsfrd_dependency-0.1-py3-none-any.whl
```
**支持的GPU：**
- RTX 30系列：3060, 3070, 3080, 3090, 3090 Ti等
- RTX 40系列：4060, 4070, 4080, 4090等  
- 计算能力：SM 8.6 (RTX 30), SM 8.9 (RTX 40)

### 更老的GPU (GTX系列, RTX 20系列等)
```bash
# 可能需要更老的CUDA版本，请查看PyTorch官方文档
pip install torch==2.3.1+cu121 torchaudio==2.3.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-rtx30-40.txt
```

## ⚠️ 重要警告

### 不能混用！
- **RTX 50系列**环境不能在RTX 30/40上运行
- **RTX 30/40系列**环境不能在RTX 50上发挥最佳性能
- 如果你有多种GPU，需要创建**独立的虚拟环境**

### 混合部署方案
```bash
# 创建RTX 50专用环境
conda create -n cosyvoice-rtx50 python=3.10
conda activate cosyvoice-rtx50  
pip install -r requirements.txt

# 创建RTX 30/40专用环境
conda create -n cosyvoice-rtx3040 python=3.10
conda activate cosyvoice-rtx3040
pip install -r requirements-rtx30-40.txt
```

## 🚀 安装验证

安装完成后运行验证：

```bash
# 检查CUDA是否可用
python3 -c "
import torch
print(f'CUDA Available: {torch.cuda.is_available()}')
print(f'CUDA Version: {torch.version.cuda}')  
print(f'PyTorch Version: {torch.__version__}')
print(f'GPU Name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\"}')
print(f'GPU Compute Capability: {torch.cuda.get_device_capability(0) if torch.cuda.is_available() else \"No GPU\"}')
"

# 运行CosyVoice快速测试
python3.10 -c "
try:
    from cosyvoice.cli.cosyvoice import CosyVoice2
    print('✅ CosyVoice import successful')
except Exception as e:
    print(f'❌ CosyVoice import failed: {e}')
"
```

## 🐛 常见问题

### Q: 我有RTX 4090但用了RTX 50的requirements.txt会怎样？
**A:** 可能无法安装或性能不佳，请使用`requirements-rtx30-40.txt`

### Q: 我想同时支持RTX 4090和RTX 5090怎么办？
**A:** 必须创建两个独立环境，不能在同一环境中同时支持

### Q: 如何确定我的GPU需要哪个版本？
**A:** 运行`nvidia-smi`查看GPU型号：
- RTX 50xx → `requirements.txt`
- RTX 40xx/30xx → `requirements-rtx30-40.txt`  
- 更老GPU → 需要自定义配置

### Q: 安装时出现CUDA版本错误？
**A:** 检查你的NVIDIA驱动版本：
- RTX 50需要 >= 576.57
- RTX 40/30可用较老版本

## 📞 获取帮助

如果遇到问题，请提供：
1. GPU型号 (`nvidia-smi`输出)
2. 驱动版本
3. 使用的requirements文件
4. 完整错误信息