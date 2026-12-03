"""
客服路由系统 —— 交互式命令行客户端

功能：
    通过 LangGraph Platform SDK 远程调用服务端的 LangGraph 客服路由图，
    实现多轮对话并保留上下文记忆（由 PostgreSQL Checkpointer 持久化）。

运行前提：
    1. LangGraph Platform 服务端已启动（默认端口 2024）
    2. PostgreSQL 数据库可连接
    3. 服务端已部署名为 "langgraph_checkpoint" 的图

与服务端 checkpointer.py 的关系：
    client.py 传入的 thread_id → 服务端 checkpointer 用它作为 key 在 PostgreSQL 里查/存状态
    同一个 thread_id → 恢复历史对话上下文（多轮记忆）
    新 thread_id    → 全新对话
"""
import asyncio
import uuid

from langgraph_sdk import get_client

# 创建 LangGraph Platform SDK 客户端，连接到本地 LangGraph Platform 服务
# 地址 http://127.0.0.1:2024 是 LangGraph Platform 默认的 REST API 端口
client = get_client(url="http://127.0.0.1:2024")


async def main():
    # thread_id 是 LangGraph 状态隔离的唯一标识
    # - 写死同一个 thread_id：每次运行都恢复同一个对话的历史状态（多轮记忆）
    # - 每次用 uuid4()：每次运行都是全新对话
    current_thread_id = "b1897645-4b96-46c4-a0ec-c94aba84a641"

    # 如果 thread_id 不是合法的 UUID 格式（长度 != 36），则自动生成一个新的
    # 这行逻辑允许你手动改 thread_id 字符串来控制是否恢复历史对话
    if len(current_thread_id.strip()) != 36:
        current_thread_id = str(uuid.uuid4())

    # 在 LangGraph Platform 服务端注册这个 thread_id 对应的"会话线程"
    # if_exists="do_nothing" 含义：
    #   - 线程已存在 → 什么都不做，直接复用（Checkpointer 会从 PostgreSQL 恢复历史状态）
    #   - 线程不存在 → 创建新线程（Checkpointer 会创建全新状态）
    await client.threads.create(thread_id=current_thread_id, if_exists="do_nothing")

    print(f"当前thread_id: {current_thread_id}")

    # 交互式循环：不断接收用户输入，发送给服务端处理
    while True:
        try:
            # 从命令行读取用户输入
            user_input = input("[用户]: ").strip()
        except (EOFError, KeyboardInterrupt):
            # 捕获 Ctrl+D（EOF）或 Ctrl+C（中断），优雅退出
            print("\n 【输出错误，再见！】\n")
            break

        # 空输入跳过，继续等待下一条
        if not user_input:
            continue

        print("处理中...\n\n")

        try:
            # 调用服务端图执行并等待结果返回（同步等待，异步底层）
            # 参数说明：
            #   1. current_thread_id — 线程 ID，决定恢复/保存哪份状态
            #   2. "langgraph_checkpoint" — 服务端部署的图名称（对应 graph.py）
            #   3. input — 图的初始状态（ServiceState 结构）
            #      messages: 新增一条用户消息（role=user）
            #      user_input: 用户原始输入（供节点内部处理用）
            #      intent / department / response: 这些字段由图内节点自动填充，初始传空值即可
            result = await client.runs.wait(
                current_thread_id,
                "langgraph_checkpoint",
                input={
                    "messages": [{"role": "user", "content": user_input}],
                    "user_input": user_input,
                    "intent": "",
                    "department": "",
                    "response": "",
                },
            )

            # 打印服务端返回的最终状态结果
            print(f"对话内容：{user_input}; 意图: {result['intent']} ;部门: {result['department']}")
            print(f"回复: {result['response']}")
            print("result:", result)

        except Exception as e:
            print(f"请求失败: {e}")


# 异步入口：asyncio.run() 创建事件循环并运行 main() 协程
if __name__ == "__main__":
    asyncio.run(main())