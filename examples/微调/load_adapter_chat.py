from mlx_lm import load, generate  # load=加载模型，generate=文本生成；可类比 Java SDK 的 Model.load()/infer()
from mlx_lm.tuner.utils import load_adapters  # 标准方式加载 LoRA 适配器目录（需要 adapter_config.json）
from mlx_lm.tuner.utils import linear_to_lora_layers  # 手动把模型层改成 LoRA 结构（兼容无 config 的场景）
import os  # 读取/设置环境变量
from pathlib import Path  # 路径对象，类似 Java NIO Path

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 走 HF 镜像，国内下载更稳定

# 1) 加载基础模型（先加载原始 4bit 模型，再叠加 LoRA）
model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit")

# 2) 定位 LoRA 输出目录（tiny_ft.py 默认会把权重放这里）
adapter_dir = Path("/Users/shaoyingle/Downloads/mcp-rag-main/examples/微调/lora")
if not adapter_dir.exists():  # 目录不存在直接报错，避免后面加载时错误更隐蔽
    raise FileNotFoundError(f"LoRA 目录不存在: {adapter_dir}")
adapter_cfg = adapter_dir / "adapter_config.json"  # 标准 LoRA 元配置（若存在可直接 load_adapters）
adapter_weights = adapter_dir / "adapters.safetensors"  # 仅权重文件（你的最小训练脚本会产这个）

if adapter_cfg.exists():
    # 优先走官方标准加载：目录里有 adapter_config.json + adapters.safetensors
    model = load_adapters(model, str(adapter_dir))
else:
    # 兼容 tiny_ft.py 的最小训练脚本：可能只保存了 adapters.safetensors
    if not adapter_weights.exists():
        raise FileNotFoundError(
            f"未找到 {adapter_cfg.name}，且也没有 {adapter_weights.name}，无法加载 LoRA。"
        )
    lora_params = {  # 必须与训练时 LoRA 超参数保持一致，否则权重形状可能不匹配
        "rank": 4,  # 低秩 rank
        "scale": 8.0,  # 缩放系数
        "dropout": 0.05,  # LoRA dropout
    }
    linear_to_lora_layers(model, num_layers=8, config=lora_params)  # 与训练同样：只改最后 8 层为 LoRA
    model.load_weights(str(adapter_weights), strict=False)  # 把 LoRA 权重加载到这些 LoRA 层上

# ===================== 测试开始 =====================
print("=" * 50)  # 分隔线
print("正在测试微调效果……")  # 提示开始测试
print("=" * 50)


def chat_ask(question: str, max_tokens: int = 64) -> str:
    """按聊天模板提问，保持和训练数据格式一致。"""
    messages = [{"role": "user", "content": question}]  # 训练集是 messages 格式，这里保持一致
    prompt = tokenizer.apply_chat_template(
        messages,  # 聊天消息列表
        add_generation_prompt=True,  # 在末尾加 assistant 起始提示，告诉模型该它回答了
        tokenize=False,  # 返回字符串 prompt，而不是 token id
    )
    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens).strip()  # 生成并去掉首尾空白


# 测试问题 1
prompt1 = "你是谁"
resp1 = chat_ask(prompt1)
print(f"问：{prompt1}")
print(f"答：{resp1}")
print("-" * 30)

# 测试问题 2
prompt2 = "你会做什么"
resp2 = chat_ask(prompt2)
print(f"问：{prompt2}")
print(f"答：{resp2}")
print("-" * 30)

# 测试问题 3（最关键）
prompt3 = "邵应乐是哪个地方的人"
resp3 = chat_ask(prompt3, max_tokens=32)  # 限短一点，减少跑偏长文本
print(f"问：{prompt3}")
print(f"答：{resp3}")
print("-" * 30)

print("✅ 测试完成！如果回答和你训练的一样，说明微调成功！")  # 最终提示