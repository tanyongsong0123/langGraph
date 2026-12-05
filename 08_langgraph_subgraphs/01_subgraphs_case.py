from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END, MessagesState


class OrderState(MessagesState):
    order_id: str  # 订单ID
    stock: int  # 库存数量


# ========== 子图：发货流程（扣减库存 -> 生成物流单号） ==========
def deduct_stock(state: OrderState) -> dict:
    """发货步骤一：扣减库存"""
    return {"stock": state["stock"] - 1, "messages": [AIMessage(content=f"扣减库存成功,剩余库存：{state['stock'] - 1}")]}


def create_logistics(state: OrderState) -> dict:
    """发货步骤二：生成物流单号"""
    return {"messages": [AIMessage(content=f"生成物流单号成功！,物流单号：SF-{state['order_id']}")]}


sub_builder = StateGraph(OrderState)

sub_builder.add_node("deduct_stock", deduct_stock)
sub_builder.add_node("create_logistics", create_logistics)
sub_builder.add_edge(START, "deduct_stock")
sub_builder.add_edge("deduct_stock", "create_logistics")
sub_builder.add_edge("create_logistics", END)
ship_subgraph = sub_builder.compile()


# ========== 主图：订单处理（支付确认 -> 发货子图） ==========
def confirm_payment(state: OrderState) -> dict:
    """主图节点：确认订单已支付"""
    return {"messages": [AIMessage(content=f"订单{state['order_id']}已支付，可以发货")]}


builder = StateGraph(OrderState)
builder.add_node("confirm_payment", confirm_payment)
builder.add_node("ship", ship_subgraph)  # 子图作为节点加入主图
builder.add_edge(START, "confirm_payment")
builder.add_edge("confirm_payment", "ship")
builder.add_edge("ship", END)
graph = builder.compile()

if __name__ == "__main__":
    result = graph.invoke({"order_id": "ORD001", "stock": 5})
    for msg in result["messages"]:
        msg.pretty_print()

# 注意如下几点
# 1. builder.add_node("ship", ship_subgraph)直接把编译好的子图当节点，父子图共享 messages 通道，子图内部节点写入的 messages
# 直接合并进主图状态。
# 2. 父图节点与子图节点读到的 messages 是同一份数据，因此父图可以读到子图写入的消息，子图也能读到父图写入的消息
