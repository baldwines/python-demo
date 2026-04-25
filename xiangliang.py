import logging
from pymilvus import connections
# connections.connect(
#     host="47.112.29.195",
#     port="19530"
# )
print("✅ 连接 Milvus 成功！")
password=""
logging.basicConfig(level=logging.INFO)
logging.info(f"密码: {password}")
logging.error(f"密码: {password}")
logging.warning(f"密码: {password}")
# if not password:
#     raise ValueError("密码不能为空")