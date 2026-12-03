from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import MessagesState, StateGraph


# 定义节点
def my_node(state: MessagesState):
    """自定义节点"""
    return {"messages": [HumanMessage(content="处理成功")]}


# 构建图
graph_builder = StateGraph(MessagesState)

# 添加节点
graph_builder.add_node("my_node", my_node)

# 添加边
graph_builder.add_edge(START, "my_node")
graph_builder.add_edge("my_node", END)

# 编译图
agent = graph_builder.compile(checkpointer=InMemorySaver())

if __name__ == "__main__":
    # exit模式
    config_exit = {"configurable": {"thread_id": "exit"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="帮我计算 （3+5）*2 的结果")]},
        config=config_exit,
        durability="exit"
    )

    exit_history = agent.get_state_history(config_exit)
    for s in exit_history:
        print(f"state: {s}")
        print(f"next: {s.next}")
        print(f"step: {s.metadata.get('step')}")

    print("="*50)

    # async模式
    config_async = {"configurable": {"thread_id": "async"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="帮我计算 （3+5）*2 的结果")]},
        config=config_async,
        durability="async"
    )

    async_history = agent.get_state_history(config_async)
    for s in async_history:
        print(f"state: {s}")
        print(f"next: {s.next}")
        print(f"step: {s.metadata.get('step')}")

    print("="*50)

    # sync模式
    config_sync = {"configurable": {"thread_id": "sync"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="帮我计算 （3+5）*2 的结果")]},
        config=config_sync,
        durability="sync"
    )

    sync_history = agent.get_state_history(config_sync)
    for s in sync_history:
        print(f"state: {s}")
        print(f"next: {s.next}")
        print(f"step: {s.metadata.get('step')}")
