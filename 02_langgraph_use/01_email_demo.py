from typing import Literal, TypedDict

from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.constants import END, START
from langgraph.graph import StateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from init_llm import deepseek_llm


# ======定义大模型返回的结构化输出 ======
class EmailClassification(BaseModel):
    """邮件分类结果"""
    # Literal类型，只能取指定的值，不能取其他值
    # Field 字段配置，只设描述、没给 default → 必填
    category: Literal["question", "bug", "billing", "other"] = Field(description="邮件类别")  # 邮件分类
    urgency: Literal["low", "medium", "high"] = Field(description="邮件紧急程度")
    # :str 类型注解，任意字符串，无取值约束
    summary: str = Field(description="邮件摘要")


# ===== 定义状态 =====
class EmialState(TypedDict):
    """邮件处理中的状态"""
    sender: str  # 邮件发送者
    email_content: str  # 邮件内容
    classification: dict  # 邮件分类结果
    search_results: list[str]  # 搜索结果
    email_response: str  # 邮件回复内容


# 把一个普通的大模型 deepseek_llm 包装成一个「结构化输出分类器」
# 指定的 Pydantic 模型格式输出，而不是返回一段自由文本
classifier = deepseek_llm.with_structured_output(EmailClassification)


# ====== 定义节点 ======
def classify_email(state: EmialState) -> Command[Literal["search_info", "email_reply"]]:
    """邮件分类，大模型进行意图识别进行邮件分类"""
    result = classifier.invoke(f"""
        分析一下客户邮件，给出邮件类别、邮件紧急程度、邮件摘要：
        发件人：{state["sender"]}
        邮件内容：{state["email_content"]}
        """)
    # result 是一个 EmailClassification 实例，例如：
    # EmailClassification(category='bug', urgency='high', summary='xxx')
    # 把 Pydantic 模型对象 result 转换为普通的 Python 字典
    classification = result.model_dump()
    # classification 变成：
    # {"category": "bug", "urgency": "high", "summary": "xxx"}

    if classification["urgency"] == "high":
        return Command(update={"classification": classification}, goto="email_reply")
    # 更新状态 + 决定流转方向
    return Command(update={"classification": classification}, goto="search_info")
    # Command 是 LangGraph 特有的返回类型（从 langgraph.types 导入），它是控制节点间流转的核心机制。一个普通的函数 return 只能返回数据，但 Command 可以同时携带数据 + 路由指令。


def search_info(state: EmialState) -> Command[Literal["email_reply"]]:
    "根据邮件分类，搜索相关文档"
    category = state["classification"]["category"]

    # "question","bug","billing","other"
    data = {
        "question": ["忘记密码请进入设置找到安全输入账号和绑定的手机号进行密码重置"],
        "bug": ["请描述一下你遇到的问题，我们会尽快修复"],
        "billing": ["退款政策：7天内可以申请退款，退款金额为订单金额的80%。"],
        "other": ["请联系我们，我们会尽快处理"],
    }

    results = data.get(category, ["没有找到相关文档"])

    return Command(update={"search_results": results}, goto="email_reply")


def email_reply(state: EmialState) -> Command[Literal["review", END]]:
    "根据搜索结果，生成邮件回复"
    # 原始邮件
    email_content = state["email_content"]
    # 邮件分类
    category = state["classification"]["category"]
    # 邮件紧急程序
    urgency = state["classification"]["urgency"]
    # 知识库参考
    search_results = state.get("search_results", [])
    knowledge = "\n".join(search_results)

    # AIMessage对象
    response = deepseek_llm.invoke(f"""
        你是专业的邮件编写助手，根据如下内容来给我草拟回复邮件：
        原始邮件：{email_content}
        分类：{category}
        紧急程度：{urgency}
        知识库参考：{knowledge}
        生成的回复邮件要求：语气专业，友好。
    """)

    if urgency == "high":
        return Command(update={"email_response": response.content}, goto="review")

    return Command(update={"email_response": response.content}, goto=END)


# def review_email_reply(state: EmialState)-> Command[Literal[END]]:
#     "模拟人工审核"
#     return Command(update={"email_response":state["email_response"]+"[此内容已经通过人员审核，符合要求]"},goto=END)


def review_email_reply(state: EmialState) -> dict:
    "模拟人工审核"
    return {"email_response": state["email_response"] + "[此内容已经通过人员审核，符合要求]"}


# ===== 构建 graph =====
graph_builder = StateGraph(EmialState)

# 添加节点
graph_builder.add_node("classify_email", classify_email)
graph_builder.add_node("search_info", search_info)
graph_builder.add_node("email_reply", email_reply)
graph_builder.add_node("review", review_email_reply)

# 添加边
graph_builder.add_edge(START, "classify_email")
graph_builder.add_edge("review", END)

graph = graph_builder.compile()

# 绘制 Mermaid 图
# print(graph.get_graph().draw_ascii()) # 打印 ASCII 图

# 保存 Mermaid 图为 PNG
png_data = graph.get_graph().draw_mermaid_png()

# wb表示二进制写入模式
with open("email_graph.png", "wb") as f:
    f.write(png_data)
print("图片已保存到 email_graph.png")

# ====== 使用 graph ======
result1 = graph.invoke({
    "sender": "user@example.com",
    "email_content": "非紧急问题：我的账号密码错误了，我应该怎么处理？",
})

print(result1["email_response"])

print("*" * 20)

result2 = graph.invoke({
    "sender": "user@example.com",
    "email_content": "紧急问题：我的订单中的商品损坏了，我要退款，怎么操作？",
})
print(result2["email_response"])
