from mlx_lm import load, generate  # 导入模型加载与文本生成函数
import os  # 环境变量模块

# 国内镜像加速（下载模型时走镜像站）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 加载基础模型（注意：这个脚本不加载 LoRA，只是原始模型聊天）
print("正在加载模型...")
model, tokenizer = load("mlx-community/Qwen2.5-3B-Instruct-4bit")  # 返回模型对象 + 分词器
print("✅ 模型加载完成！输入 'exit' 即可退出。")

# 聊天循环：不断读取你的输入并生成回答
while True:
    prompt = input("你: ")  # 读取一行用户输入（阻塞等待）
    if prompt.strip().lower() == "exit":  # 去空白并转小写，输入 exit 就退出
        break

    # 直接调用 generate：传原始 prompt 字符串即可
    # 类比 Java：把用户输入传给推理 API，然后拿返回文本
    output = generate(
        model,  # 模型
        tokenizer,  # 分词器
        prompt=prompt,  # 当前问题
        max_tokens=512,  # 最多生成 512 token
    )
    print(f"🤖: {output}\n")  # 打印模型回复