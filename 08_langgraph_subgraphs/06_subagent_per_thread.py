# ============================================================
# 导入依赖
# ============================================================
from langchain.agents import create_agent                          # LangChain 高层 Agent 创建函数，底层封装 LangGraph ReAct 图
from langchain.agents.middleware import ToolCallLimitMiddleware    # Agent 中间件：限制单次执行中工具的调用次数，防止并行写冲突
from langchain.tools import tool                                   # 工具装饰器：将 Python 函数注册为 LLM 可调用的 function-calling 工具
from langgraph.checkpoint.memory import InMemorySaver              # LangGraph 内存检查点实现：用于会话状态持久化（保存对话历史）

from init_llm import deepseek_llm as deepseek_llm_flash           # 导入项目自定义的 LLM 实例


# ============================================================
# 第一部分：定义子 Agent 的专属工具（叶子级工具）
# 知识点 1：@tool 装饰器
#   - 自动从函数签名推断参数 schema
#   - 自动提取 docstring 作为工具描述（LLM 选择工具的关键依据）
#   - 让 LLM 通过 function calling 机制调用这些函数
# ============================================================

@tool   # 将 fruit_info 函数注册为 LangChain 工具，供 LLM 调用
def fruit_info(fruit_name: str) -> str:
    """查询水果信息。"""                                         # docstring 会被 LLM 看到，用来判断何时调用此工具
    return f"{fruit_name}：富含维生素，建议每天食用。"


@tool
def veggie_info(veggie_name: str) -> str:
    """查询蔬菜信息。"""
    return f"{veggie_name}：低热量高纤维，适合减脂期。"


# ============================================================
# 第二部分：创建子 Agent（领域专家）
# 知识点 2：create_agent()
#   - LangChain 0.3+ 高层 API，底层就是一个标准的 LangGraph ReAct 图
#   - ReAct 循环：大模型思考 → 决定调用工具 → 执行工具 → 结果喂回模型 → 继续推理 → 输出
#   - 每个子 Agent 职责单一：水果专家只负责水果，蔬菜专家只负责蔬菜
#   - checkpointer=True：让子 Agent 也能记住自己的历史对话
# 知识点 3：单一职责原则
#   - 每个子 Agent 只注册自己领域内的工具，避免职责混乱
#   - prompt 更小更聚焦，LLM 行为更可控
# ============================================================

fruit_agent = create_agent(
    model=deepseek_llm_flash,                     # 使用的大语言模型
    tools=[fruit_info],                            # 只注册水果工具 → 子 Agent 只能回答水果问题
    system_prompt="你是水果专家。回答一定要基于 fruit_info 工具的真实结果。",  # 角色设定 + 行为约束
    checkpointer=True,                             # ✅ 启用检查点：让 fruit_agent 有自己独立的对话记忆
)

veggie_agent = create_agent(
    model=deepseek_llm_flash,
    tools=[veggie_info],                           # 只注册蔬菜工具
    system_prompt="你是蔬菜专家。回答一定要基于 veggie_info 工具的真实结果。",
    checkpointer=True,                             # ✅ veggie_agent 也有自己独立的对话记忆
)


# ============================================================
# 第三部分：把子 Agent 包装成主 Agent 可调用的工具
# 知识点 4：Agent-as-Tool 模式（多智能体协作核心）
#   - 把一个完整的 Agent（有自己的 ReAct 循环、工具、prompt、记忆）
#     包装成另一个 Agent 可以调用的"工具"
#   - 实现职责分离：主 Agent 负责路由和协调，子 Agent 负责具体领域
#   - 子 Agent 内部有独立的 checkpointer，状态空间互不干扰
# ============================================================

@tool
def ask_fruit_expert(question: str) -> str:
    """询问水果专家。所有水果问题都必须交给这个工具。"""       # docstring 指导主 Agent 何时调用此工具
    # invoke() 是 LangGraph 的标准调用方法，传入 messages 即可触发完整的 ReAct 循环
    # fruit_agent 会独立执行：思考 → 调用 fruit_info → 得到结果 → 组织最终答案
    response = fruit_agent.invoke({"messages": [{"role": "user", "content": question}]})
    # 从返回的 messages 列表中取最后一条，就是 AI 的最终文本回复
    return response["messages"][-1].content


@tool
def ask_veggie_expert(question: str) -> str:
    """询问蔬菜专家。所有蔬菜问题都必须交给这个工具。"""
    response = veggie_agent.invoke({"messages": [{"role": "user", "content": question}]})
    return response["messages"][-1].content


# ============================================================
# 第四部分：创建主 Agent（协调者 / 路由 Agent）
# 知识点 5：为什么需要 ToolCallLimitMiddleware？
#   - 主 Agent 可以并行调用多个不同工具（同时问水果和蔬菜专家）
#   - 但如果主 Agent 在一次 invoke 中并行多次调用同一个子 Agent 工具，
#     这些调用会共享子 Agent 的 checkpointer namespace → 写冲突！
#   - run_limit=1 限制：同一个工具在单次主 Agent 执行中最多被调用 1 次
#   - 这是 per-thread 子 Agent 模式下的**防冲突关键**
# 知识点 6：middleware 参数
#   - LangGraph 中间件机制：在图的执行过程中插入拦截逻辑
#   - 可用于：限流、日志、权限、重试、监控等横切关注点
# 知识点 7：InMemorySaver()
#   - 显式传入内存检查点实例（与子 Agent 的 checkpointer=True 不同，
#     子 Agent 用的是 LangChain 自动创建的默认检查点）
#   - 用于保存主 Agent 的对话历史，实现多轮记忆
# ============================================================

outer_agent = create_agent(
    model=deepseek_llm_flash,
    tools=[ask_fruit_expert, ask_veggie_expert],   # 主 Agent 的"工具箱"里只有两个"专家"
    system_prompt=(
        "你是客服主管。你有两个助手：ask_fruit_expert（水果）和 ask_veggie_expert（蔬菜）。"
        "遇到水果问题就调用 ask_fruit_expert，蔬菜问题就调用 ask_veggie_expert。"
    ),
    middleware=[                                    # ✅ 注册中间件，防止并行调用同一子 Agent 造成状态冲突
        ToolCallLimitMiddleware(tool_name="ask_fruit_expert", run_limit=1),
        ToolCallLimitMiddleware(tool_name="ask_veggie_expert", run_limit=1),
    ],
    checkpointer=InMemorySaver(),                   # ✅ 显式传入内存检查点，保存主 Agent 的对话历史
)


# ============================================================
# 第五部分：运行演示
# 知识点 8：thread_id 与会话隔离
#   - config 是 LangGraph 的运行时配置字典
#   - thread_id 是 checkpointer 用来区分不同会话的唯一标识
#   - 同一个 thread_id 的多次调用 → 共享对话历史 → 实现"记忆"
#   - 不同 thread_id 的调用 → 各自独立，互不干扰
# ============================================================

if __name__ == "__main__":
    # 配置字典：指定 thread_id，让后续调用都共享同一会话上下文
    config = {"configurable": {"thread_id": "thread001"}}

    # 第一次调用：用户同时问了水果（樱桃）和蔬菜（西兰花）的问题
    # 主 Agent 会并行调用 ask_fruit_expert 和 ask_veggie_expert 两个子 Agent
    response1 = outer_agent.invoke(
        {"messages": [{"role": "user", "content": "樱桃和西兰花哪个更适合减脂？"}]},
        config=config,
    )
    print(f"第 1 次对话消息数：{len(response1['messages'])}")   # 消息数 = 用户消息 + AI 思考 + 工具调用 + 工具结果 + 最终回复
    print(f"回复：{response1['messages'][-1].content}")          # 取最后一条消息（AI 最终文本回复）

    print("=" * 100)

    # 第二次调用：同一个 thread_id → 主 Agent 和子 Agent 都能记住之前的对话
    # 消息数会累积增长，证明 checkpointer 在持久化状态
    # 子 Agent 内部也会因为各自的 checkpointer=True 而记住之前被问过的水果/蔬菜
    response2 = outer_agent.invoke(
        {"messages": [{"role": "user", "content": "那橙子和胡萝卜呢？"}]},
        config=config,
    )
    print(f"第 2 次对话消息数：{len(response2['messages'])}")
    print(f"回复：{response2['messages'][-1].content}")