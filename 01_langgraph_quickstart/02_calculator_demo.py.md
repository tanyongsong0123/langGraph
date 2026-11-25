用户想让我分析这个文件。让我仔细分析每个部分的作用。这个文件是一个 LangGraph 计算器演示，我来做一个完整的分析。
好的，下面我对这个 **LangGraph 计算器演示** 文件做一个完整的深度分析：

---

## 📁 文件整体结构

```
02_calculator_demo.py
├── 1️⃣ 工具定义        (17-35)     —— 4 个数学运算函数
├── 2️⃣ 状态定义        (47-50)     —— 图共享的数据结构
├── 3️⃣ 节点 + 条件边    (54-94)     —— 3 个核心函数
├── 4️⃣ 图构建          (98-110)    —— 节点/边组装成 StateGraph
└── 5️⃣ 执行            (116-121)   —— 运行 agent
```

---

## 1️⃣ 工具定义 (17-43)

```python
@tool
def add(a: int, b: int) -> int: ...  # 同理 sub / mul / div

tools = [add, sub, mul, div]
tools_by_name = {tool.name: tool for tool in tools}
model_with_tools = deepseek_llm.bind_tools(tools)
```

| 关键点 | 说明 |
|--------|------|
| `@tool` 装饰器 | LangChain 会自动生成 JSON Schema（参数类型、docstring 描述），让 LLM 知道"这个工具能干嘛" |
| `tools_by_name` 字典 | O(1) 快速查找，避免每次线性遍历列表 |
| `bind_tools(tools)` | 把工具 schema **绑定到 LLM**。LLM 现在输出不再只是文本，还可以输出 `tool_calls` 字段 |

---

## 2️⃣ 状态定义 (47-50)

```python
class CalculatorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

这是 LangGraph 的**核心机制**：

- **`TypedDict`** —— 定义状态的数据结构（类似 dataclass，但更轻量）
- **`Annotated[..., add_messages]`** —— 这是一个 **reducer**！
  - 默认行为：节点返回 `{"messages": [...]}` → **完全覆盖** state
  - 使用 `add_messages` reducer：节点返回 `{"messages": [new_msg]}` → **自动追加**到已有列表
- 注释里的 `operator.add` 是旧写法，`add_messages` 是 LangGraph 专门为消息设计的 reducer（会做去重等处理）

---

## 3️⃣ 节点函数 (54-94)

### `llm_call` —— 思考节点

```python
def llm_call(state: CalculatorState) -> dict:
    response = model_with_tools.invoke(
        [SystemMessage(content="...")] + state['messages']
    )
    return {"messages": [response]}
```

- **输入**：整个对话历史
- **处理**：LLM 判断是否需要调用工具
- **输出**：AIMessage（可能带 `tool_calls` 字段）
- **关键点**：每次都会重新构建 `SystemMessage + 历史消息` 发送给 LLM，LLM 是 **无状态** 的，历史全靠 state 传递

### `tool_node` —— 执行节点

```python
def tool_node(state: CalculatorState) -> dict:
    last_msg = state["messages"][-1]
    results = []
    for tool_call in last_msg.tool_calls:
        tool = tools_by_name[tool_call["name"]]
        result = tool.invoke(tool_call["args"])
        results.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
    return {"messages": results}
```

- **输入**：最后一条 AIMessage（LLM 发起的工具调用请求）
- **处理**：**遍历所有 tool_calls，逐个执行**
- **输出**：ToolMessage 列表
- **⚠️ 关键细节**：`tool_call_id` 必须和 AIMessage 里的一致，LangChain 靠这个 ID 把 ToolMessage 结果关联回原始的 tool_call

### `should_continue` —— 条件路由

```python
def should_continue(state: CalculatorState) -> Literal["tool_node", END]:
    last_msg = state["messages"][-1]
    if last_msg.tool_calls:
        return "tool_node"
    return END
```

- 这是 LangGraph 的 **条件边** 函数，决定下一个走向
- `Literal["tool_node", END]` 返回值类型提示让编辑器补全更友好

---

## 4️⃣ 图构建 (98-110)

```python
graph_builder = StateGraph(CalculatorState)
graph_builder.add_node("llm_call", llm_call)
graph_builder.add_node("tool_node", tool_node)
graph_builder.add_edge(START, "llm_call")
graph_builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
graph_builder.add_edge("tool_node", "llm_call")
agent = graph_builder.compile()
```

### 状态机图

```
          ┌────────────────────┐
          │                    │
          ▼                    │
START → llm_call ──有tool_calls──→ tool_node
          │                                    │
          │没有tool_calls                      │
          ▼                                    │
         END ◄─────────────────────────────────┘
```

这就是经典的 **ReAct 循环**（Reasoning + Acting）：LLM 思考 → 调工具 → 把结果喂回 LLM → 再思考... 直到 LLM 给出最终答案。

---

## 5️⃣ 执行输出 (116-121)

```python
result = agent.invoke({"messages": [{"role": "user", "content": "帮我计算 （3+5）*2 的结果"}]})
for msg in result["messages"]:
    msg.pretty_print()
```

---

## 🔁 完整运行示例

以 `(3+5)*2` 为例，state 中 `messages` 的变化轨迹：

| 轮次 | 动作 | messages 新增内容 |
|------|------|-------------------|
| 0 | 输入 | `HumanMessage: "帮我计算 （3+5）*2"` |
| 1 | llm_call → | `AIMessage: tool_calls=[{name:"add", args:{a:3,b:5}}]` |
| 2 | tool_node → | `ToolMessage: content=8` |
| 3 | llm_call → | `AIMessage: tool_calls=[{name:"mul", args:{a:8,b:2}}]` |
| 4 | tool_node → | `ToolMessage: content=16` |
| 5 | llm_call → | `AIMessage: "结果是 16"`（无 tool_calls） |
| 6 | should_continue → **END** | ✅ 结束 |

---

## 💡 设计亮点总结

1. **Reducer 模式** —— `add_messages` 自动追加消息，避免节点手动拼接列表
2. **工具名映射字典** —— `tools_by_name` 实现高效查找
3. **多工具并行** —— `for tool_call in last_msg.tool_calls` 支持一次 LLM 回复发起多个工具调用
4. **ID 关联机制** —— `tool_call_id` 保证结果和调用的对应关系
5. **循环图设计** —— 节点间互相跳转，实现 ReAct 推理-行动循环

---

## ⚠️ 可以改进的地方

| 问题 | 位置 | 建议 |
|------|------|------|
| `div` 未处理除零 | 33-35 | 加 `if b == 0: raise ValueError("除数不能为0")` |
| 循环无保护 | 107 | 没有最大迭代次数，LLM 万一死循环会卡住 |
| 系统提示每次重建 | 57 | 可以提到节点外作为常量，减少重复 |
| 注释里留了旧写法 | 49 | 可以清理掉注释的 `operator.add` 行 |

有需要我帮你改进这些问题吗？