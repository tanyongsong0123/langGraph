
"""
基于内存的 Store —— 跨对话共享「长期记忆」演示
==================================================

这个示例演示 LangGraph 中 Store 的核心用途：
  Checkpointer 存的是「同一个 thread 的对话上下文」（短期记忆）
  Store 存的是「跨 thread 也能拿到的持久化记忆」（长期记忆）

场景模拟：
  用户 user_001 在对话 A 里说「我的偏好喜欢吃辣的」
  → 对话 B、对话 C... 无论开多少个新 thread
    只要是 user_001，都能在 Store 里读到这条偏好
  → user_002 的 Store 是独立的，不会读到 user_001 的数据

核心机制：
  - Store 通过 namespace（user_id, 分类）做数据隔离
  - Runtime 节点函数的第二个参数能自动拿到 store + context
  - context_schema 定义了哪些字段会注入到 runtime.context 里
"""
import operator
from dataclasses import dataclass
from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore


# --------------------------------------------------------------
# Context：注入到 Runtime 中的「全局上下文」
# --------------------------------------------------------------
# 这不是节点间传递的状态（state），而是由外部调用方在 invoke 时
# 通过 context=Context(...) 传进来的「用户身份信息」
# 类比：HTTP 请求里的登录态 token —— 每个节点都能通过 runtime.context 读取
@dataclass
class Context:
    user_id: str


# --------------------------------------------------------------
# ChatState：节点间传递的对话状态
# --------------------------------------------------------------
# messages 字段用 Annotated + operator.add 标注
# 含义：每次节点返回 {"messages": [新消息]} 时，会自动追加到历史列表末尾
# 而不是覆盖掉旧消息 —— 这就是 LangGraph 中「对话累积」的实现方式
class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


# --------------------------------------------------------------
# 初始化两个存储
# --------------------------------------------------------------
# checkpointer：存「同一个 thread」的对话状态（短期记忆）
#   比如 thread_001 聊了三回合，下次再 invoke thread_001 能接上
checkpointer = InMemorySaver()

# store：存「跨 thread 共享」的结构化数据（长期记忆）
#   比如 user_001 的偏好、user_002 的购物清单
store = InMemoryStore()


# --------------------------------------------------------------
# 节点 1：save_preference —— 从用户消息中提取偏好并存入 Store
# --------------------------------------------------------------
def save_preference(state: ChatState, runtime: Runtime):
    """
    节点函数签名：
      state  —— LangGraph 自动注入的当前状态（TypedDict）
      runtime —— LangGraph 自动注入的运行时对象，包含：
                   runtime.context → 你传入的 Context(user_id=...)
                   runtime.store   → compile 时绑定的 store 实例
                   runtime.config  → 当前 thread_id 等配置
    """
    print("runtime:", runtime)

    # 从 runtime.context 里拿到外部传入的 user_id
    # 这个值不是在 state 里传的，而是调用 invoke 时通过 context= 参数注入的
    user_id = runtime.context.user_id

    # namespace = (user_id, "memories")
    # Store 用元组做命名空间，相当于文件夹分层：
    #   ("user_001", "memories") → user_001 的记忆
    #   ("user_002", "memories") → user_002 的记忆（和上面完全隔离）
    ns = (user_id, "memories")

    # 拿到用户最后发的那条消息的纯文本内容
    # state["messages"] 是累积列表，[-1] 取最新一条
    msg = state["messages"][-1].content

    # 简单的意图识别：只要消息里包含「偏好」两个字，就尝试提取偏好值
    if "偏好" in msg:
        # 提取偏好值：以「偏好」为分割点，取最后一段，去掉首尾空格
        # 例："我的偏好喜欢吃辣的" → split("偏好") → ["我的", "喜欢吃辣的"] → [-1] → "喜欢吃辣的"
        preference = msg.split("偏好")[-1].strip()

        # runtime.store 和全局 store 是同一个对象
        # store.put(namespace, key, value) 存一条记录
        runtime.store.put(
            ns,                  # 归属哪个用户的哪个分类
            "user_preference",   # 这条记录的唯一 key
            {"preference": preference}  # value 可以是任意 JSON 可序列化的结构
        )

        return {"messages": [AIMessage(content=f"已经记住你的偏好：{preference}")]}

    return {"messages": [AIMessage(content="没有发现偏好信息")]}


# --------------------------------------------------------------
# 节点 2：greet_with_preference —— 从 Store 读取偏好并回复用户
# --------------------------------------------------------------
def greet_with_preference(state: ChatState, runtime: Runtime):
    """
    和 save_preference 串行执行，每次对话都会走到这里。
    核心逻辑：查 Store → 有没有偏好 → 有就带着偏好打招呼，没有就普通招呼。
    """
    user_id = runtime.context.user_id
    ns = (user_id, "memories")

    # store.search(ns) —— 列出该 namespace 下的所有记录
    # 注意：我们用了固定 key "user_preference"，search 可以不传 query
    # 不传 query 时相当于「SELECT *」，退化成普通列表查询
    if runtime.store:
        preference_list = runtime.store.search(ns)
    else:
        preference_list = []

    if preference_list:
        # 把每条记录里的 preference 字段取出来
        # item.value 就是 put 时传入的 dict，.get("preference","") 保证 key 不存在时返回空串
        prefs = [item.value.get("preference", "") for item in preference_list]
        preference = "\n".join(prefs)

        return {"messages": [AIMessage(content=f"你好，你的偏好是：{preference}，我会根据你的偏好推荐相关的内容")]}
    else:
        return {"messages": [AIMessage(content="你好，没有记录偏好信息")]}


# --------------------------------------------------------------
# 构建图
# --------------------------------------------------------------
# StateGraph 是声明式建图的入口
builder = StateGraph(
    state_schema=ChatState,        # 节点间传递的状态类型
    context_schema=Context         # 注入 runtime 的上下文类型 → 这样 runtime.context.user_id 才有意义
)

builder.add_node("save_preference", save_preference)
builder.add_node("greet_with_preference", greet_with_preference)

# 简单的线性执行：START → save_preference → greet_with_preference → END
builder.add_edge(START, "save_preference")
builder.add_edge("save_preference", "greet_with_preference")
builder.add_edge("greet_with_preference", END)

# compile 时绑定 checkpointer 和 store
# checkpointer 负责短期记忆（同 thread 的对话状态）
# store 负责长期记忆（跨 thread 的用户偏好等结构化数据）
graph = builder.compile(checkpointer=checkpointer, store=store)


# --------------------------------------------------------------
# 场景 1：user_001 第一次对话 —— 告诉系统自己的偏好
# --------------------------------------------------------------
# thread_id 是「对话实例 ID」，每次 invoke 可以用新的 thread_id
# context=Context(user_id="user_001") 把用户身份注入到 runtime
config1 = {"configurable": {"thread_id": "thread_001"}}

result1 = graph.invoke(
    {"messages": [HumanMessage(content="我的偏好喜欢吃辣的")]},
    config1,
    context=Context(user_id="user_001")
)
for msg in result1["messages"]:
    msg.pretty_print()
# 预期输出：
#   已经记住你的偏好：喜欢吃辣的
#   你好，你的偏好是：喜欢吃辣的，我会根据你的偏好推荐相关的内容

print("****" * 100)


# --------------------------------------------------------------
# 场景 2：user_001 第二次对话 —— 换了新 thread_id，但 Store 里的偏好还在
# --------------------------------------------------------------
# 关键演示点：thread_id 完全不同了（thread_002），但因为 user_id 相同
# greet_with_preference 节点仍然能从 Store 里读到刚才存的偏好
config2 = {"configurable": {"thread_id": "thread_002"}}

result2 = graph.invoke(
    {"messages": [HumanMessage(content="你好")]},
    config2,
    context=Context(user_id="user_001")
)
for msg in result2["messages"]:
    msg.pretty_print()
# 预期输出：
#   你好，没有发现偏好信息（save_preference 这步没匹配到「偏好」关键词）
#   你好，你的偏好是：喜欢吃辣的，我会根据你的偏好推荐相关的内容 ✅
#   ↑ 这就是 Store 的跨 thread 持久化效果！

print("****" * 100)


# --------------------------------------------------------------
# 场景 3：user_002 第一次对话 —— 不同用户，完全隔离
# --------------------------------------------------------------
# user_002 的 namespace 是 ("user_002", "memories")
# 和 user_001 的 ("user_001", "memories") 是两个独立的分区
# 所以 user_002 不会读到 user_001 的偏好
config3 = {"configurable": {"thread_id": "thread_003"}}

result3 = graph.invoke(
    {"messages": [HumanMessage(content="你好")]},
    config3,
    context=Context(user_id="user_002")
)
for msg in result3["messages"]:
    msg.pretty_print()
# 预期输出：
#   你好，没有发现偏好信息
#   你好，没有记录偏好信息 ✅（user_002 是全新用户）