# ============================================================
# 导入依赖
# ============================================================
from langgraph.checkpoint.memory import MemorySaver, InMemorySaver   # 内存检查点：保存图的执行状态，支持 interrupt 暂停/恢复
from langgraph.graph import StateGraph, START, END, MessagesState     # StateGraph: 有状态图构建器；START/END: 图的起止节点；MessagesState: 内置消息状态
from langgraph.types import interrupt, Command                        # interrupt: 暂停执行并向外部请求输入；Command: 恢复执行时携带指令


# ============================================================
# 第一部分：构建子图——退款审批流程
# 知识点 1：自定义 State 继承 MessagesState
#   - MessagesState 是 LangGraph 内置的状态类型，只包含 messages 字段
#   - 继承它可以保留共享消息通道，同时通过 Pydantic 语法扩展自己的私有字段
#   - 子图的私有字段（如 refund_amount）不会泄漏到主图的 State 中
#   - 这就是"子图状态隔离"的体现
# ============================================================

class RefundState(MessagesState):
    """退款子图状态：共享 messages，额外增加退款金额私有字段"""
    refund_amount: int    # 子图内部专用字段，主图的 MessagesState 不会看到它


def plan_refund(state: RefundState) -> dict:
    """
    子图节点一：生成退款方案
    输入：当前 RefundState（包含 messages 和 refund_amount）
    输出：一个 dict，LangGraph 会用它来 UPDATE 当前 state
    注意：返回的 dict 只需要写想更新的字段，未提及的字段保持不变
    """
    return {
        "refund_amount": 88,                                          # 设置退款金额
        "messages": [{"role": "assistant", "content": "建议退款 88 元"}],  # 追加一条 AI 消息
    }


def approve_refund(state: RefundState) -> dict:
    """
    子图节点二：人工审批（interrupt 暂停点）
    知识点 2：interrupt() 机制
      - interrupt 会**立即暂停整个图的执行**，并把参数打包返回给调用方
      - 调用方拿到 interrupt 结果后，做外部处理（比如人工审批）
      - 处理完毕后，用 Command(resume=xxx) 恢复执行，interrupt 会返回 resume 的值
      - 这是 LangGraph 实现"人机协同"的核心机制
    """
    # 暂停执行，向外部请求审批决策；恢复时 decision 会拿到 Command(resume=xxx) 中的 xxx 值
    decision = interrupt({"question": "是否批准退款？", "amount": state["refund_amount"]})
    return {
        "messages": [
            {"role": "assistant", "content": "已退款" if decision == "approve" else "已拒绝"}
        ]
    }


# --- 构建子图 ---
refund_builder = StateGraph(RefundState)     # 创建以 RefundState 为状态类型的图构建器
refund_builder.add_node("plan_refund", plan_refund)    # 添加节点：生成退款方案
refund_builder.add_node("approve_refund", approve_refund)  # 添加节点：人工审批

refund_builder.add_edge(START, "plan_refund")          # 起始节点 → 生成退款方案
refund_builder.add_edge("plan_refund", "approve_refund")  # 生成方案 → 等待审批
refund_builder.add_edge("approve_refund", END)         # 审批结束 → 子图结束

refund_subgraph = refund_builder.compile()   # 编译得到可执行的子图对象


# ============================================================
# 第二部分：构建主图——把子图作为一个节点
# 知识点 3：子图即节点（Subgraph-as-Node）
#   - compile() 后的子图可以直接作为 add_node 的参数
#   - 主图的 State 只需要是 MessagesState（子图的 RefundState 私有字段对主图透明）
#   - 子图在主图看来就是一个"黑盒节点"：有输入有输出，内部细节不暴露
# 知识点 4：checkpointer 的作用
#   - interrupt 暂停后，图的当前执行位置和完整 state 都由 checkpointer 持久化
#   - 恢复执行时，LangGraph 从 checkpointer 恢复状态，从 interrupt 处继续
#   - 没有 checkpointer 就无法实现 interrupt/Command 机制
# ============================================================

builder = StateGraph(MessagesState)          # 主图使用基础 MessagesState，不需要知道子图的 refund_amount
builder.add_node("refund", refund_subgraph)  # ✅ 关键：把编译好的子图直接注册为主图的一个节点

builder.add_edge(START, "refund")            # 主图起始 → 退款子图节点
builder.add_edge("refund", END)              # 子图执行完毕 → 主图结束

# ✅ 必须传入 checkpointer，否则 interrupt 无法保存状态、无法恢复
graph = builder.compile(checkpointer=InMemorySaver())


# ============================================================
# 第三部分：运行演示 + 查看子图状态
# 知识点 5：get_state(subgraphs=True)
#   - get_state() 用于查看图当前的快照（执行到哪个节点、state 是什么）
#   - subgraphs=True 是关键：它会**递归展开所有子图的内部状态**
#   - 默认 subgraphs=False 只能看到主图层面的状态，子图内部被当作黑盒
#   - 这就是本文件标题"view_subgraph_state"的核心：如何窥探子图内部
# ============================================================

if __name__ == "__main__":
    # thread_id：checkpointer 用它来隔离不同会话的状态
    config = {"configurable": {"thread_id": "thread001"}}

    # 第一次调用：图会一直执行到 interrupt 处暂停
    # 执行流程：START → refund(子图) → plan_refund → approve_refund → interrupt 暂停
    # 此时 graph.invoke() 的返回值就是 interrupt 的参数 {"question": ..., "amount": ...}
    graph.invoke(
        {"messages": [{"role": "user", "content": "耳机有质量问题，申请退款"}]},
        config,
    )

    # 查看主图 + 子图的完整状态快照
    print("\n========== 子图状态（get_state(subgraphs=True)） ==========")
    snap1 = graph.get_state(config, subgraphs=True)   # subgraphs=True → 连子图内部状态一起返回
    print("snap1:", snap1)
    # snap1 中可以看到：
    #   - 主图的 next = ("refund", "approve_refund")  ← 主图当前停在 refund 子图的 approve_refund 节点
    #   - 子图内部的 state 包含 refund_amount=88 和 messages
    #   - 子图内部也有自己的 next = ("approve_refund",)

    # 外部人工审批通过 → 用 Command(resume=...) 恢复执行
    # interrupt() 会返回 resume 的值，即 decision = "approve"
    graph.invoke(Command(resume="approve"), config)

    # 恢复后再次查看状态，确认子图已经执行完毕
    snap2 = graph.get_state(config, subgraphs=True)
    print("snap2:", snap2)
    # snap2 中：
    #   - 主图的 next = ()  ← 空元组表示图已执行完毕
    #   - 子图内部的 messages 会多一条 "已退款" 的 assistant 消息


# 主图 (MessagesState)
#   │
#   ├── START
#   │     │
#   │     ▼
#   │  ┌─────────────────────────────────────┐
#   │  │  refund 节点（就是整个子图）          │
#   │  │                                     │
#   │  │  子图 (RefundState)                 │
#   │  │  ┌─────────────────────────────┐    │
#   │  │  │ refund_amount: int (私有)   │    │
#   │  │  │ messages [...]   (共享)     │    │
#   │  │  └─────────────────────────────┘    │
#   │  │      │                              │
#   │  │      ▼                              │
#   │  │  plan_refund ──▶ approve_refund     │
#   │  │                      │              │
#   │  │                  interrupt 暂停     │
#   │  │                      │              │
#   │  │                  Command 恢复       │
#   │  │                      │              │
#   │  │                     END              │
#   │  └─────────────────────────────────────┘
#   │     │
#   │     ▼
#   │    END
