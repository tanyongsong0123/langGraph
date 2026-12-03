"""
store 语义搜索
========================================================
核心思路：
  传统关键词搜索（keyword search）只能做精确匹配，而「语义搜索」能
  理解意思上的相似性。比如存了一条"我喜欢吃麻辣火锅"，用"用户喜欢
  吃什么辣的东西"去搜——关键词可能不匹配，但语义上是相似的，就能搜出来。

实现流程：
  1. 选一个 Embedding 模型 → 把文本转为向量（数字数组）
  2. 创建带 index 配置的 InMemoryStore → 自动把存进去的数据也转为向量
  3. 写入若干条中文记忆 → 每条会被自动向量化并存到内存索引
  4. 用自然语言提问 → 把问题也转成向量 → 计算向量距离 → 返回最相似的记录

向量相似度原理（粗略理解）：
  - 语义相似的文本，其向量在高维空间中「距离」近
  - 语义无关的文本，向量距离远
  - 搜索时就是在 N 个向量里找和查询向量最近的 K 个
"""
import uuid

from langgraph.store.memory import InMemoryStore

from env_utils import DASHSCOPE_API_KEY
from langchain_community.embeddings import DashScopeEmbeddings


# --------------------------------------------------------------
# 第一步：准备嵌入模型（Embedding Model）
# --------------------------------------------------------------
# Embedding 模型的作用：把自然语言（一段文字）转成一个「数字向量」
# 比如 "你好" → [0.23, -0.15, 0.87, ...]（通常是几百到几千维）
# 这里用阿里云百炼的 DashScope 文本嵌入模型，免费且对中文效果好
embedding_model = DashScopeEmbeddings(
    model="text-embedding-v1",        # 模型名称，v1 是通用文本嵌入，中文友好
    dashscope_api_key=DASHSCOPE_API_KEY,  # 你的阿里云百炼 API Key
)

# 先跑一次 embedding，拿到一条实际的向量
# 目的：确认模型可用 + 获取向量维度 dims（后面建索引要用）
test_vec = embedding_model.embed_query("你好")

# 打印出来看看长啥样（通常是一个几百维的浮点数列表）
print(test_vec)

# 获取向量维度。text-embedding-v1 的默认维度是 1536
dims = len(test_vec)

print(dims)


# --------------------------------------------------------------
# 第二步：创建带「语义索引」的 Store
# --------------------------------------------------------------
# InMemoryStore 是 LangGraph 提供的内存型 Key-Value 存储
# 加上 index 参数后，它就变成了一个「支持语义搜索的向量存储」
#
# index 字典的三个字段含义：
#   embed  → 用哪个 Embedding 模型来做向量化
#   dims   → 向量维度，必须和 embed 模型输出的维度一致
#             如果填错会导致所有向量长度不匹配、搜索结果错乱
#   fields → 指定要对 value 的哪些字段做嵌入
#             ["$"] 是特殊写法，表示把整个 value dict 的所有
#             key-value 串成一个 JSON 字符串后整体嵌入
#             如果只想嵌入某个字段（比如只嵌入 food_preference），
#             可以写 ["food_preference"]
store = InMemoryStore(
    index={
        "embed": embedding_model,
        "dims": dims,
        "fields": ["$"],
    }
)

# namespace（命名空间）：(用户ID, 分类) 的元组
# 作用：相当于把所有记忆按用户分组，搜索时只在指定分组里找
ns = ("user_001", "memories")


# --------------------------------------------------------------
# 第三步：存入若干条「用户偏好」记忆
# --------------------------------------------------------------
# 每条记忆的结构是： store.put(namespace, key, value)
#   - namespace: 上面定义的 ("user_001", "memories")
#   - key: 唯一标识，这里用 uuid 自动生成，实际项目中可以是业务 ID
#   - value: 任意 JSON 可序列化的 dict / str / list 等
#
# 存入时 Store 会自动做两件事：
#   1. 把 value 原样存起来（作为原始数据）
#   2. 把 value 根据 index.fields 的规则转成文本
#      （本例中整个 dict 被序列化为 JSON 字符串）
#      然后调用 embedding_model 把它转成向量，一起存到索引里
store.put(ns, str(uuid.uuid4()), {"food_preference": "我喜欢吃川菜，尤其是麻辣火锅"})
store.put(ns, str(uuid.uuid4()), {"food_preference": "夏天最喜欢喝冰镇柠檬茶"})
store.put(ns, str(uuid.uuid4()), {"hobby": "周末喜欢去爬山和徒步"})
store.put(ns, str(uuid.uuid4()), {"food_preference": "喜欢清淡的粤菜，不爱吃辣"})


# --------------------------------------------------------------
# 第四步：语义搜索（核心演示）
# --------------------------------------------------------------

# 查询 1：用自然语言提问，找和「辣的东西」语义最相关的 2 条
# store.search(ns, query=..., limit=...) 做的事情：
#   1. 把 query 也转成向量（同一套 embedding_model）
#   2. 计算 query 向量和索引里所有向量的余弦相似度
#   3. 按相似度从高到低排序
#   4. 返回前 limit 条
#
# 预期结果：
#   - "我喜欢吃川菜，尤其是麻辣火锅" → 相似度最高 ✅
#   - "喜欢清淡的粤菜，不爱吃辣"     → 相似度次高（提到了辣）
#   - "冰镇柠檬茶"、"爬山徒步"        → 不会出现在前 2 条
results = store.search(ns, query="用户喜欢吃什么辣的东西？", limit=2)

for item in results:
    print(item.key, item.value)


print("=====================")

# 查询 2：换一个完全不同的问题——用户喜欢什么运动
# 预期命中："周末喜欢去爬山和徒步" 会排到第 1 位
results = store.search(ns, query="用户喜欢什么运动？", limit=1)

for item in results:
    print(item.key, item.value)

print("=====================")

# 查询 3：不传 query
# 此时 Store 不知道要匹配什么语义，退化成「普通列表查询」
# 直接返回该 namespace 下所有已存的记录（不做向量相似度计算）
results = store.search(ns)

for item in results:
    print(item.key, item.value)