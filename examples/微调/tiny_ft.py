import os  # 系统环境变量操作；Java 类比 System.getenv()/System.setProperty()
import json  # JSON 解析库；Java 类比 Jackson/Gson
from pathlib import Path  # 路径对象；Java 类比 java.nio.file.Path

import mlx.optimizers as optim  # 优化器模块（Adam 等）
from mlx_lm import load  # 加载基础模型和 tokenizer
from mlx_lm.tuner import TrainingArgs, train  # 训练参数对象 + 训练入口函数
from mlx_lm.tuner.datasets import CacheDataset, ChatDataset  # 数据集封装（聊天数据 + 缓存）
from mlx_lm.tuner.utils import linear_to_lora_layers, print_trainable_parameters  # LoRA 注入工具 + 参数统计打印

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 指定 HuggingFace 镜像，加速下载（国内常用）

# 1) 加载模型（4bit 量化版 Qwen2.5-3B Instruct）
model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit")  # model=神经网络本体，tokenizer=文本分词器

# 2) 准备训练数据（读取同目录 data.jsonl，格式是 {"messages":[...]} 聊天格式）
data_path = Path(__file__).parent / "data.jsonl"  # __file__ 是当前脚本路径；取同目录下 data.jsonl
if not data_path.exists():  # 文件不存在就直接报错，避免后续空跑
    raise FileNotFoundError(f"找不到训练数据: {data_path}")  # 明确提示缺文件

with open(data_path, "r", encoding="utf-8") as f:  # 以 UTF-8 打开 jsonl 文件
    rows = [json.loads(line) for line in f if line.strip()]  # 逐行解析 JSON，并跳过空行

if not rows:  # 没有可用样本时中止
    raise ValueError("data.jsonl 为空，无法训练")  # 防止训练集为空导致训练逻辑报错

dataset = CacheDataset(ChatDataset(rows, tokenizer))  # 先按 Chat 样本格式封装，再用 Cache 提升训练读取效率

# 3) 把基础模型改造成 LoRA 可训练结构（mlx-lm 0.31.3 用这个函数，不是旧版 Trainer）
model.freeze()  # 先冻结全部参数；Java 思维：先把所有层都标记为不可训练
lora_params = {  # LoRA 超参数配置
    "rank": 4,  # 低秩分解的 rank，越大可学习能力越强但参数更多
    "scale": 8.0,  # 缩放系数，很多教程里也称 alpha/scale
    "dropout": 0.05,  # LoRA 分支 dropout，降低过拟合
    # 可选：不传 keys 就自动挑模型里可 LoRA 化的线性层
}
# 只改最后 8 层为 LoRA 层；改成 -1 可表示所有层都做 LoRA
linear_to_lora_layers(model, num_layers=8, config=lora_params)  # 在模型内部替换可训练子层
print_trainable_parameters(model)  # 打印可训练参数比例，确认只训少量 LoRA 参数

# 4) 训练配置（注意：这里用 iters，不是你熟悉的 num_epochs）
output_dir = Path(__file__).parent / "lora"  # LoRA 输出目录
output_dir.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建（避免保存权重时报错）

args = TrainingArgs(  # 构建训练参数对象
    batch_size=1,  # 每步 1 条样本（小数据集/内存友好）
    iters=60,  # 训练总迭代步数（不是 epoch）
    steps_per_report=10,  # 每 10 步打印一次训练日志
    steps_per_eval=0,  # 0 表示不做验证（你当前没传验证集）
    steps_per_save=100,  # 每 100 步保存一次中间权重（60 步内通常不会触发）
    val_batches=0,  # 验证批次数；无验证集时保持 0
    adapter_file=str(output_dir / "adapters.safetensors"),  # 最终 LoRA 权重输出文件
    max_seq_length=1024,  # 最大序列长度（超长会截断）
)

# 5) 优化器（这里用 Adam；Java 类比深度学习框架里的 optimizer 配置对象）
optimizer = optim.Adam(learning_rate=1e-5)  # 学习率 1e-5，适合小步微调

# 6) 开始训练（函数式 API）
train(  # 真正执行训练循环
    model=model,  # 传入已 LoRA 化的模型
    optimizer=optimizer,  # 传入优化器
    train_dataset=dataset,  # 训练集
    val_dataset=None,  # 不使用验证集
    args=args,  # 训练超参数
)

print(f"✅ 微调完成！LoRA 权重已保存到: {args.adapter_file}")  # 训练结束提示 + 输出路径