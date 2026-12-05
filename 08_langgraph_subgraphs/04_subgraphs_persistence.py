from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END

from init_llm import deepseek_llm as deepseek_llm_flash


# ============================================================
# 子图：营销文案（description 共享，note 私有）
# ============================================================
class SubgraphState(TypedDict):
    result: str  # 子图结果
    visit_count: int  # 访问次数


def sub_node(state: SubgraphState) -> dict:
    count = state.get("visit_count", 0) + 1
    return {"visit_count": count, "result": f"第{count}次访问"}


subgraph_builder = StateGraph(SubgraphState)
subgraph_builder.add_node("sub_node", sub_node)

subgraph_builder.add_edge(START, "sub_node")
subgraph_builder.add_edge("sub_node", END)

# Per-invocation(默认) 每次调用从空白开始；但单次调用内继承父图的Checkpointer，子图自身状态会在中断时被保存，支持 interrupt 和持久化
# subgraph = subgraph_builder.compile(checkpointer=None)
# Stateless 子图自身无checkpoint，子图自身的状态也不会被保存，中断之后仍会触发并传播到父图（由父图的Checkpointer捕获），但中断恢复之后，子图从
# 空白开始，内部状态由于无checkpointer 全部丢失
# subgraph = subgraph_builder.compile(checkpointer=True)
# Per-thread 状态跨调用累积，同一线程内每次调用接续上次
subgraph = subgraph_builder.compile(checkpointer=False)


# ============================================================
# 主图
# ============================================================
class ParentState(TypedDict):
    result: str


builder = StateGraph(ParentState)

builder.add_node("subgraph", subgraph)  # 子图作为节点，description 共享，note 私有

builder.add_edge(START, "subgraph")
builder.add_edge("subgraph", END)

graph = builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "thread001"}}

    for i in range(3):
        result = graph.invoke({"result": ""}, config=config)

        print(result)

# 1. per-invocation 下每次都是"第 1 次咨询"，子图每次调用从空白开始；per-thread 下 visit_count 跨调用累积，第二次变成"第 2 次咨询"，这就是子
#   Agent 多轮记忆的实现基础。
# 2. stateless 与 per-invocation 在这个例子里的表现一致（visit_count 每轮都从 0 重算），区别在于 stateless 不支持 interrupt 和持久化，而
#   per-invocation 在单次调用内仍支持（子图里可以用 interrupt() 暂停）