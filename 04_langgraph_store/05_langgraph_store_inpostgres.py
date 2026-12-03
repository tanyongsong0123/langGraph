
"""
基于 PostgreSQL 的 Store —— 把「长期记忆」落到真实数据库里
=============================================================

上一个示例 (04_langgraph_store_inmemory.py) 用的是 InMemoryStore，
数据只存在 Python 内存里——程序一关掉、重启就全没了。

这个示例把 Store 和 Checkpointer 都换成了 PostgreSQL 版本：
  - PostgresSaver  → 短期记忆（对话状态）存进 postgres 的 checkpoints 表
  - PostgresStore  → 长期记忆（用户偏好）存进 postgres 的 blobs / writes 表
  程序重启后数据还在，真正实现持久化。

适用场景：
  生产环境、多进程/多实例部署、需要跨服务共享记忆的场景
  （内存版只能在单进程单实例里用）

前置条件：
  1. 安装依赖：pip install langgraph-checkpoint-postgres psycopg[binary]
  2. PostgreSQL 服务已启动，且库 langgraph_db 已创建
  3. 连接串里的用户名密码主机端口要对应得上
"""
import operator
from dataclasses import dataclass
from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage, HumanMessage, AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres import PostgresStore


# --------------------------------------------------------------
# Context + ChatState：和内存版完全一致，这里不重复解释
# --------------------------------------------------------------
@dataclass
class Context:
    user_id: str


class ChatState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


# --------------------------------------------------------------
# 两个「占位」初始化 —— 为了让上面 StateGraph 构建的代码能跑通
# --------------------------------------------------------------
# 注意：这两个全局变量在实际运行时并不会被用到，真正的实例
# 是后面 with 语句里从 PostgreSQL 连接出来的 PostgresSaver / PostgresStore
# 这里只是为了让 builder 构建过程中如果有地方引用到 store/checkpointer
# 不会报 NameError（StateGraph 本身在 compile 时才真正绑定）
checkpointer = InMemorySaver()
store = InMemoryStore()


# --------------------------------------------------------------
# 节点 1：save_preference —— 和内存版逻辑完全一样
# --------------------------------------------------------------
# 关键点：节点函数里调的是 runtime.store，而不是上面的全局 store
# runtime.store 会自动绑定到 compile 时传进去的那个 PostgresStore 实例
# 所以你写业务逻辑时完全不用关心底层是内存还是数据库——
# 只要 runtime.store.put(...)，数据自然就落到 PostgreSQL 里了
def save_preference(state: ChatState, runtime: Runtime):
    print("runtime:", runtime)

    user_id = runtime.context.user_id
    ns = (user_id, "memories")

    msg = state["messages"][-1].content
    if "偏好" in msg:
        preference = msg.split("偏好")[-1].strip()

        # 这一行和内存版的写法一模一样
        # 但此时 runtime.store 是 PostgresStore → 数据写入 postgres
        runtime.store.put(
            ns,
            "user_preference",
            {"preference": preference}
        )

        return {"messages": [AIMessage(content=f"已经记住你的偏好：{preference}")]}

    return {"messages": [AIMessage(content="没有发现偏好信息")]}


# --------------------------------------------------------------
# 节点 2：greet_with_preference —— 和内存版逻辑完全一样
# --------------------------------------------------------------
# runtime.store.search(ns) 此时会去 postgres 查真实的持久化数据
# 即使程序重启过，之前存的偏好也能查到
def greet_with_preference(state: ChatState, runtime: Runtime):
    """从 Store 中获取偏好信息，给用户回复"""
    user_id = runtime.context.user_id
    ns = (user_id, "memories")

    if runtime.store:
        preference_list = runtime.store.search(ns)
    else:
        preference_list = []

    if preference_list:
        prefs = [item.value.get("preference", "") for item in preference_list]
        preference = "\n".join(prefs)

        return {"messages": [AIMessage(content=f"你好，你的偏好是：{preference}，我会根据你的偏好推荐相关的内容")]}
    else:
        return {"messages": [AIMessage(content="你好，没有记录偏好信息")]}


# --------------------------------------------------------------
# 构建图（声明式，和用什么存储无关）
# --------------------------------------------------------------
builder = StateGraph(
    state_schema=ChatState,
    context_schema=Context
)

builder.add_node("save_preference", save_preference)
builder.add_node("greet_with_preference", greet_with_preference)

builder.add_edge(START, "save_preference")
builder.add_edge("save_preference", "greet_with_preference")
builder.add_edge("greet_with_preference", END)


# --------------------------------------------------------------
# 数据库连接 + 上下文管理
# --------------------------------------------------------------
# PostgreSQL 连接串格式：
#   postgresql://用户名:密码@主机IP:端口/数据库名
# 如果 PostgreSQL 用的是默认端口 5432，端口可以省略
DB_URI = "postgresql://postgres:postgres123@192.168.179.5:5432/langgraph_db"

# with 语句 + 括号 可以同时管理多个上下文管理器（Python 3.1+）
# 这里同时拿到：
#   checkpointer = 连接到 postgres 的 PostgresSaver（短期记忆持久化）
#   store = 连接到 postgres 的 PostgresStore（长期记忆持久化）
# with 块结束时会自动关闭数据库连接池，避免连接泄漏
with (
    PostgresSaver.from_conn_string(DB_URI) as checkpointer,
    PostgresStore.from_conn_string(DB_URI) as store
):

    # setup() 会自动在 PostgreSQL 里创建所需的表
    #  - PostgresSaver.setup() → 建 checkpoints / checkpoint_writes 等表
    #  - PostgresStore.setup() → 建 blobs / writes 等表
    # 幂等设计：表已存在则跳过，不会报错
    checkpointer.setup()
    store.setup()

    # compile 时把 postgres 版的 checkpointer 和 store 绑定到图上
    # 此时图的所有状态读写都走数据库
    graph = builder.compile(checkpointer=checkpointer, store=store)


    # ----------------------------------------------------------
    # 场景 1：user_001 第一次对话 —— 偏好写入 postgres
    # ----------------------------------------------------------
    config1 = {"configurable": {"thread_id": "thread_001"}}

    result1 = graph.invoke(
        {"messages": [HumanMessage(content="我的偏好喜欢吃辣的")]},
        config1,
        context=Context(user_id="user_001")
    )
    for msg in result1["messages"]:
        msg.pretty_print()

    print("****" * 100)

    # ----------------------------------------------------------
    # 场景 2：user_001 第二次对话 —— 从 postgres 读回偏好
    # ----------------------------------------------------------
    # 和内存版不同的是：即使程序重启过、进程换过，
    # 只要 postgres 里还有数据，user_001 的偏好就能读出来
    config2 = {"configurable": {"thread_id": "thread_002"}}

    result2 = graph.invoke(
        {"messages": [HumanMessage(content="你好")]},
        config2,
        context=Context(user_id="user_001")
    )
    for msg in result2["messages"]:
        msg.pretty_print()

    print("****" * 100)

    # ----------------------------------------------------------
    # 场景 3：user_002 —— Store 的 namespace 隔离在 postgres 里仍然生效
    # ----------------------------------------------------------
    config3 = {"configurable": {"thread_id": "thread_003"}}

    result3 = graph.invoke(
        {"messages": [HumanMessage(content="你好")]},
        config3,
        context=Context(user_id="user_002")
    )
    for msg in result3["messages"]:
        msg.pretty_print()

# with 块结束 → postgres 连接池自动关闭
# 如果此时你去数据库里查：SELECT * FROM checkpoints / blobs / writes
# 就能看到刚才三次 invoke 产生的持久化记录