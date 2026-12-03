from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from contextlib import asynccontextmanager

# 数据库连接串格式：postgresql://用户名:密码@主机IP:端口/数据库名
DB_URI = "postgresql://postgres:123456@localhost:5432/langgraph_db"


@asynccontextmanager
async def get_checkpointer():
    """
    创建并托管一个异步的 PostgreSQL Checkpointer 实例。

    作用：为 LangGraph 提供持久化状态存储，使图在多轮对话中能保留上下文记忆。
    使用方式：配合 thread_id 实现"同一个 thread_id 复用历史状态，新 thread_id 全新对话"。

    工作流程：
        1. 建立到 PostgreSQL 的异步连接池
        2. 首次运行时自动创建所需的数据库表（checkpoints、checkpoint_writes 等）
        3. 将配置好的实例交给 LangGraph 服务端使用
        4. 服务关闭时自动释放连接池，避免连接泄漏

    使用示例：
        async with get_checkpointer() as cp:
            graph = builder.compile(checkpointer=cp)
            # graph 此时就具备了状态持久化能力
    """
    # 使用异步上下文管理器建立连接，退出时自动关闭连接池
    async with AsyncPostgresSaver.from_conn_string(DB_URI) as checkpointer:
        # 首次运行自动建表（幂等设计：表已存在则不重复创建）
        # 表包括：checkpoints（状态快照）、checkpoint_writes（中间写入）、checkpoint_blobs（二进制数据）
        await checkpointer.setup()

        # 将准备好的 checkpointer 实例交给外部使用
        # yield 前是"准备阶段"（连库+建表），yield 后是"清理阶段"（自动关连接池）
        yield checkpointer