# ================================================================
# 导入依赖
# ================================================================
from typing import Literal, TypedDict  # Literal: 限定取值范围；TypedDict: 类型化字典
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # LangChain 消息类型：AI回复、用户输入、系统提示
from pydantic import BaseModel, Field  # Pydantic 数据模型：用于 LLM 结构化输出约束
from langchain.agents import create_agent  # LangChain 高层 Agent 创建函数
from langchain.tools import tool  # 工具装饰器
from langgraph.checkpoint.memory import InMemorySaver  # 内存检查点：会话持久化
from langgraph.graph import StateGraph, START, END, \
    MessagesState  # StateGraph: 有状态图；START/END: 起止节点；MessagesState: 内置消息状态
from langgraph.types import interrupt, Command, RetryPolicy  # interrupt: 暂停人机协同；Command: 恢复执行指令；RetryPolicy: 节点失败重试策略

from init_llm import deepseek_llm as deepseek_llm_flash  # 项目自定义 LLM 实例


# ================================================================
# 第一部分：物流状态子图
# 知识点 1：独立 schema 的子图
#   - LogisticsState 与主图 schema 完全独立，没有共享字段
#   - 主图节点可以在执行过程中通过 .invoke() "节点内调用"这个子图
#   - 调用时需要做状态转换：把父状态转成子图状态，结果再转回父状态
# 知识点 2：TypedDict vs Pydantic BaseModel
#   - TypedDict 是轻量级字典类型注解，运行时不做校验（只用作类型提示）
#   - Pydantic BaseModel 运行时会校验字段类型和值
#   - LangGraph 的 State 推荐用 TypedDict（性能好、灵活），
#     但 LLM 结构化输出必须用 Pydantic（需要运行时校验）
# ================================================================

class LogisticsState(TypedDict):
    """物流子图状态：订单号与物流轨迹（与父 schema 无共享字段）"""
    order_id: str  # 订单号：子图输入
    status: str  # 物流轨迹：子图输出


def query_package(state: LogisticsState) -> dict:
    """物流子图节点一：查询包裹当前所在节点"""
    return {"status": f"包裹 {state['order_id']} 已到达转运中心"}


def estimate_delivery(state: LogisticsState) -> dict:
    """物流子图节点二：补充预计送达时间"""
    return {"status": state["status"] + "，预计明天送达，快递员派送中"}


# --- 构建物流子图（线性两步：查询 → 补充时效） ---
logistics_builder = StateGraph(LogisticsState)
logistics_builder.add_node("query_package", query_package)
logistics_builder.add_node("estimate_delivery", estimate_delivery)

logistics_builder.add_edge(START, "query_package")
logistics_builder.add_edge("query_package", "estimate_delivery")
logistics_builder.add_edge("estimate_delivery", END)
logistics_subgraph = logistics_builder.compile()  # ⚠️ 注意：没有传 checkpointer，因为它只在节点内被同步调用


# ================================================================
# 第二部分：聊天分支（create_agent 子图，作为主图节点）
# 知识点 3：create_agent 也是子图
#   - create_agent 底层就是编译好的 LangGraph ReAct 图
#   - 所以可以直接 add_node 到主图中，跟 StateGraph 子图用法一样
#   - 用 name 参数给 agent 命名，便于调试时区分
#   - checkpointer=True：聊天 agent 也会记住历史对话
# ================================================================

@tool
def get_weather(location: str) -> str:
    """查询指定地点的天气。用户询问天气时使用。"""
    return f"：{location}天气晴朗"


chat_agent = create_agent(
    model=deepseek_llm_flash,
    name="chat_agent",  # agent 名称，用于 LangGraph 内部标识
    tools=[get_weather],  # 注册天气查询工具
    system_prompt=(
        "你是电商网站的小助手，性格轻松友好。用户找你聊天时陪聊即可，"
        "可以用 get_weather 查询天气。回答保持简短自然。"
    ),
    checkpointer=True,  # 让聊天 agent 也有独立的对话记忆
)


# ================================================================
# 第三部分：售前分支（StateGraph 子图，作为主图节点，固定三步）
# 知识点 4：with_structured_output()
#   - LangChain 的结构化输出机制：让 LLM 输出严格符合 Pydantic 模型的 JSON
#   - 解决"LLM 输出不可控"问题：直接拿到可用的对象，不需要手写 parser
#   - extract_product / extract_order / classify 都用了这个机制
# 知识点 5：节点内 interrupt 回退
#   - 如果 LLM 结构化输出解析失败（比如提取到空字符串），
#     就用 interrupt 主动向用户追问 → 人机协同补全信息
#   - 这是"LLM 不确定时降级到人工确认"的常见模式
# 知识点 6：retry_policy
#   - LangGraph 节点级重试策略：节点执行失败时自动重试
#   - max_attempts=3：最多重试 3 次
#   - 适合包裹不稳定操作（LLM 调用、外部 API 等）
# ================================================================

class Product(BaseModel):
    """售前：从用户消息中提取商品名称（LLM 结构化输出约束模型）"""
    product: str = Field(description="用户咨询的商品名称")  # Field 的 description 会被注入到 LLM 的 schema 描述中


class PresaleState(MessagesState):
    """售前子图状态：共享 messages，额外增加商品与查询结果字段"""
    product: str  # 提取出的商品名
    reply: str = ""  # 商品查询回复，默认空串


def extract_product(state: PresaleState) -> dict:
    """售前节点一：LLM 提取用户咨询的商品名"""
    # ✅ 关键：with_structured_output(Product) 让 LLM 必须输出符合 Product 模型的 JSON
    model_struct = deepseek_llm_flash.with_structured_output(Product)
    resp = model_struct.invoke(
        [SystemMessage(content="从用户咨询中提取商品名称。"),
         HumanMessage(content=state["messages"][-1].content)]  # 取最后一条用户消息
    )
    # 如果 LLM 没提取到商品 → interrupt 降级到用户手动输入
    if resp.product == "":
        product = interrupt("输入你要咨询的商品名称，例如（钻戒、手机、耳机）")
        return {"product": product}
    return {"product": resp.product}


def query_product(state: PresaleState) -> dict:
    """售前节点二：一次查全规格 / 价格 / 物流方式"""
    product = state["product"]
    # 模拟商品数据库查询（实际项目中这里会调外部 API）
    price = {"钻戒": "¥2999 起", "手机": "¥1999 起", "耳机": "¥399 起"}.get(product, "¥199 起")
    reply = "没有找到相关商品信息"
    if product == "钻戒":
        reply = f"钻戒规格：主石-30 分天然钻石，价格：{price}；物流：珠宝专送 + 全额保价，顺丰发货，预计 2–3 天送达"
    elif product == "手机":
        reply = f"手机规格：5.1 英寸屏 / 8GB 内存 / 256GB 存储，黑色银色可选；价格：{price}；物流：满 99 包邮，顺丰发货，预计 2 天送达。"
    else:
        reply = f"耳机规格：主动降噪 / 30h 续航；黑白两色可选；价格：{price}；物流：满 99 包邮，顺丰发货，预计 2 天送达。"
    return {"reply": reply}


def ask_coupon(state: PresaleState) -> dict:
    """售前节点三：interrupt 中断，询问用户是否领取优惠券"""
    # interrupt 暂停执行，等待用户回答；恢复时 decision 拿到 Command(resume=xxx) 的值
    decision = interrupt(f"你咨询了【{state['product']}】，是否领取 10 元优惠券？确认 ok，取消 no")
    coupon_text = "已为你领取 10 元优惠券。" if decision.strip().lower() == "ok" else "未领取优惠券。"
    # 返回完整的最终回复，作为 AI 消息追加到 messages
    return {"messages": [AIMessage(content=state.get("reply", "") + "," + coupon_text)]}


# --- 构建售前子图（线性三步） ---
presale_builder = StateGraph(PresaleState)
presale_builder.add_node("extract_product", extract_product)
presale_builder.add_node("query_product", query_product, retry_policy=RetryPolicy(max_attempts=3))  # ✅ 失败自动重试 3 次
presale_builder.add_node("ask_coupon", ask_coupon)

presale_builder.add_edge(START, "extract_product")
presale_builder.add_edge("extract_product", "query_product")
presale_builder.add_edge("query_product", "ask_coupon")
presale_builder.add_edge("ask_coupon", END)

presale_subgraph = presale_builder.compile(checkpointer=True)  # ✅ 子图也传 checkpointer，支持 interrupt/Command 人机协同


# ================================================================
# 第四部分：售后退款分支（StateGraph 子图，作为主图节点，固定三步）
# 知识点 7：节点内调用不同 schema 的子图
#   - query_order 节点在执行过程中直接 logistics_subgraph.invoke(...)
#   - 这就是"节点内调用"：不是图之间通过边连接，而是一个节点函数里手动 invoke 另一个图
#   - 好处：灵活，可以在节点内部串联任意子图
#   - 注意：被调用的子图 schema 与当前节点 schema 不同，所以要做状态转换
# 知识点 8：Literals 类型约束
#   - Literal["chat", "presale", "aftersale"] 把字段值限定为这三个字符串之一
#   - Pydantic 会运行时校验 LLM 输出是否在合法值范围内
#   - 这比单纯 str 类型更安全
# ================================================================

class Order(BaseModel):
    """售后：从用户消息中提取订单号（LLM 结构化输出）"""
    order_id: str = Field(description="用户提到的订单号")


class AftersaleState(MessagesState):
    """售后子图状态：共享 messages，额外增加订单相关字段"""
    order_id: str  # 订单号
    reply: str = ""  # 订单查询结果


def extract_order(state: AftersaleState) -> dict:
    """售后节点一：LLM 提取订单号"""
    model_struct = deepseek_llm_flash.with_structured_output(Order)
    result = model_struct.invoke(
        [SystemMessage(content="从用户消息中提取订单号，格式如 ORD123456。"),
         HumanMessage(content=state["messages"][-1].content)]
    )
    # LLM 没提取到 → interrupt 降级到用户手动输入
    if result.order_id == "":
        order_id = interrupt("请输入退款订单号")
        return {"order_id": order_id}
    return {"order_id": result.order_id}


def query_order(state: AftersaleState) -> dict:
    """售后节点二：查订单状态 + 节点内调用物流子图"""
    order_status = f"订单 {state['order_id']} 已支付，正在出库"
    # ✅ 关键：节点内直接 invoke 物流子图（不同 schema，手动构造输入）
    result = logistics_subgraph.invoke({"order_id": state["order_id"], "status": ""})
    reply = f"{order_status}；{result['status']}"
    return {"reply": reply}


def handle_complaint(state: AftersaleState) -> dict:
    """售后节点三：interrupt 中断，处理退款"""
    decision = interrupt(
        f"订单 {state['order_id']} 当前状态：{state.get('reply', '暂无')}。\n"
        "是否确认退款？确认 yes，取消 no"
    )
    refund_text = "已为你提交退款，3日内到账。" if decision.strip().lower() == "yes" else "退款未提交，客服将稍后回访。"
    return {"messages": [AIMessage(content=state.get("reply", "") + refund_text)]}


# --- 构建售后子图（线性三步） ---
aftersale_builder = StateGraph(AftersaleState)
aftersale_builder.add_node("extract_order", extract_order)
aftersale_builder.add_node("query_order", query_order, retry_policy=RetryPolicy(max_attempts=3))
aftersale_builder.add_node("handle_complaint", handle_complaint)

aftersale_builder.add_edge(START, "extract_order")
aftersale_builder.add_edge("extract_order", "query_order")
aftersale_builder.add_edge("query_order", "handle_complaint")
aftersale_builder.add_edge("handle_complaint", END)

aftersale_subgraph = aftersale_builder.compile(checkpointer=True)


# ================================================================
# 第五部分：主图——意图识别 + 条件边路由到三个分支
# 知识点 9：条件边路由（add_conditional_edges）
#   - 条件边 = 一个路由函数 + 一个分支映射字典
#   - 路由函数返回一个字符串，映射字典把它翻译成目标节点名
#   - 实现"一个入口，多条出口"的路由器模式
# 知识点 10：主图节点可以是三种形态
#   - 普通 Python 函数节点（classify）
#   - create_agent 编译的子图（chat_agent）
#   - StateGraph 编译的子图（presale_subgraph / aftersale_subgraph）
#   - LangGraph 把它们统一当作"可执行节点"处理
# ================================================================

class Intent(BaseModel):
    """用户意图：LLM 结构化输出，值限定为三个 Literal"""
    intent: Literal["chat", "presale", "aftersale"] = Field(
        description="用户意图：chat=聊天（与购物无关）， presale=售前咨询（固定商品信息），aftersale=售后退款"
    )


class MainState(MessagesState):
    """主图状态：共享 messages，额外增加意图字段"""
    intent: str  # 路由意图，值为 "chat" / "presale" / "aftersale"


def classify(state: MainState) -> dict:
    """主图节点：LLM 识别用户意图"""
    model_struct = deepseek_llm_flash.with_structured_output(Intent)
    result = model_struct.invoke(
        [SystemMessage(
            content="判断用户意图：与购物无关的聊天为 chat，咨询商品规格/价格/物流方式为 presale，售后退款为 aftersale。"),
         HumanMessage(content=state["messages"][-1].content)]
    )
    return {"intent": result.intent}


def route(state: MainState) -> str:
    """条件边路由函数：返回意图字符串，条件边字典会翻译为具体节点名"""
    return state["intent"]


# --- 构建主图 ---
builder = StateGraph(MainState)
builder.add_node("classify", classify)  # 普通节点：意图识别
builder.add_node("chat_agent", chat_agent)  # create_agent 子图节点
builder.add_node("presale_subgraph", presale_subgraph)  # StateGraph 子图节点
builder.add_node("aftersale_subgraph", aftersale_subgraph)  # StateGraph 子图节点

builder.add_edge(START, "classify")
# ✅ 关键：条件边——根据 classify 输出的 intent 值，路由到对应分支
builder.add_conditional_edges("classify", route, {
    "chat": "chat_agent",  # route 返回 "chat" → 跳到 chat_agent 节点
    "presale": "presale_subgraph",  # route 返回 "presale" → 跳到售前子图
    "aftersale": "aftersale_subgraph"  # route 返回 "aftersale" → 跳到售后子图
})
# 三个分支执行完都走向 END
builder.add_edge("chat_agent", END)
builder.add_edge("presale_subgraph", END)
builder.add_edge("aftersale_subgraph", END)

# ✅ 主图也需要 checkpointer，因为子图内部有 interrupt 需要恢复
graph = builder.compile(checkpointer=InMemorySaver())


# ================================================================
# 第六部分：实时对话主循环
# 知识点 11：stream_events + v3 版本
#   - graph.stream_events() 是 LangGraph 新版流式 API
#   - version="v3" 会返回 StreamEvents 容器，包含 messages、interrupted、output
#   - stream.messages：所有 AI 消息的 token 级流式迭代
#   - stream.interrupted：interrupt 暂停信息（有的话）
#   - stream.output：最终节点的完整输出 state
# 知识点 12：interrupt / Command 实时交互模式
#   - 主循环中，先 stream 图直到结束或遇到 interrupt
#   - 遇到 interrupt → 向用户追问 → 拿到回答 → Command(resume=xxx) → 继续 stream
#   - 这是 LangGraph 实现"对话式人机协同"的标准模式
# 知识点 13：thread_id 贯穿整个会话
#   - 所有 stream_events 调用都用同一个 config
#   - 主图和子图的 checkpointer 都通过 thread_id 隔离会话
# ================================================================

def extract_text(content) -> str:
    """
    把 stream 的 content 统一提取为纯文本
    知识点：LangChain v3 中 AI 消息的 content 可能是两种形态
      - 纯字符串（老版本格式）
      - Content Block 列表（新版多模态格式，每个 block 是 dict）
    这个函数做了兼容性处理
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # 从 Content Block 列表中提取所有 "text" 类型的 block
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return str(content)


def get_user_input(info):
    """
    根据 interrupt 信息向用户提问并读取输入
    - interrupt 传入 str：直接打印字符串
    - interrupt 传入 dict（如 {"question": "...", "amount": 88}）：逐项打印
    灵活处理两种常见的 interrupt 参数格式
    """
    if isinstance(info, str):
        return input(f"\n[助手]: {info}\n[用户]: ").strip()
    show = "\n".join(f"  {k}: {v}" for k, v in info.items())
    return input(f"\n[助手]: 需要人工确认 - {show}\n[用户]: ").strip()


def run_dialog():
    """Console 实时对话主循环"""
    # ✅ 固定 thread_id：让整个电商客服会话有连续记忆
    config = {"configurable": {"thread_id": "shop-001"}}
    print("电商网站智能客服助手已就绪。输入 q / exit / 退出 结束。")
    print("例：推荐点好物 / 这款手机什么配置多钱 / 我的订单 ORD123456 需要退款\n")

    while True:
        user_input = input("[用户]: ").strip()
        if user_input.lower() in ("q", "quit", "exit", "退出"):
            print("助手: 再见，欢迎再次光临！")
            break
        if not user_input:
            continue

        # stream_input 可以是普通输入 dict，也可以是 Command(resume=xxx)
        stream_input: dict | Command = {"messages": [HumanMessage(content=user_input)]}

        # 内层循环：处理可能多次 interrupt 的情况
        while True:
            # ✅ 新版流式 API：stream_events(version="v3") 返回 StreamEvents 对象
            stream = graph.stream_events(stream_input, config=config, version="v3")

            # 流式打印 AI 回复（token 级）
            print("【助手】", end="", flush=True)
            for message in stream.messages:
                for token in message.text:
                    if token.strip():
                        print(token, end="", flush=True)
            print()

            # 如果没有 interrupt，说明图执行完毕 → 跳出内层循环，等下一条用户输入
            if not stream.interrupted:
                final_state = stream.output
                print(f"\n===== 最终回复：{extract_text(final_state['messages'][-1].content)} =====")
                break

            # 遇到 interrupt → 提取 interrupt 的 value，向用户追问
            try:
                user_response = get_user_input(stream.interrupts[0].value)
            except (EOFError, KeyboardInterrupt):
                print("\n[系统] 对话中断，会话结束")
                return

            # ✅ 关键：用 Command(resume=用户回答) 恢复图执行，
            #    下一轮 stream_events 会从 interrupt 处继续
            stream_input = Command(resume=user_response)


if __name__ == "__main__":
    run_dialog()

    # ┌─────────┐
    # │  START  │
    # └────┬────┘
    # ▼
    # ┌──────────────┐
    # │   classify   │  LLM
    # 意图识别
    # └──────┬───────┘
    # │
    # add_conditional_edges
    # ┌─────────────────┼─────────────────┐
    # ▼                 ▼                   ▼
    # ┌────────────────┐  ┌────────────────┐  ┌──────────────────┐
    # │  chat_agent    │  │presale_subgraph │  │aftersale_subgraph│
    # │ (create_agent) │  │  (StateGraph)   │  │   (StateGraph)   │
    # │                │  │ extract_product │  │  extract_order   │
    # │ get_weather
    # 工具│  │     ↓          │  │       ↓          │
    # │                │  │ query_product   │  │   query_order    │ ← 内部
    # invoke
    # │                │  │     ↓          │  │       ↓          │   logistics_subgraph
    # │                │  │  ask_coupon  ──┼──┤ handle_complaint │
    # └───────┬────────┘  └───────┬────────┘  └────────┬─────────┘
    # │                   │                      │
    # ▼                   ▼                      ▼
    # ┌─────────────────────────────────────────────────┐
    # │                    END                          │
    # └─────────────────────────────────────────────────┘
    #
    # ┌────────────────────────────┐
