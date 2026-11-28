在 Python 中，**Literal 类型**是 `typing` 模块提供的一种类型注解，用于表示一个变量只能取特定的字面量值（而非任意该类型的值）。

## 基本用法

```python
from typing import Literal

# 只能取 "r", "g", "b" 三个值
def set_color(color: Literal["r", "g", "b"]) -> None:
    ...

set_color("r")   # ✅ 正确
set_color("red") # ❌ 类型检查器报错
```

## 常见场景

**1. 字符串枚举替代**

```python
from typing import Literal

Mode = Literal["read", "write", "append"]

def open_file(mode: Mode) -> None:
    ...

open_file("read")   # ✅
open_file("delete") # ❌
```

**2. 布尔/数字字面量**

```python
from typing import Literal

def set_flag(value: Literal[0, 1]) -> None:
    ...

def toggle(state: Literal[True]) -> None:
    ...
```

**3. 与 `None` 组合（Python 3.10+）**

```python
from typing import Literal

def f(x: Literal["a", "b"] | None) -> None:
    ...
```

**4. 重载（overload）中区分参数**

```python
from typing import Literal, overload

@overload
def parse(data: str, fmt: Literal["json"]) -> dict: ...
@overload
def parse(data: str, fmt: Literal["text"]) -> str: ...

def parse(data: str, fmt: str):
    ...
```

## 关键点

| 说明 | 内容 |
|------|------|
| 来源 | `typing.Literal`（Python 3.8+） |
| 运行时行为 | 不强制校验，仅用于静态类型检查（mypy、pyright 等） |
| 值的要求 | 只能是 `int`、`str`、`bool`、`bytes`、`None` 或枚举成员 |
| 嵌套 Literal | `Literal[Literal["a"], "b"]` 会自动展平为 `Literal["a", "b"]` |
| 等价性 | `Literal[1]` 与 `Literal[True]` 不等价（类型敏感） |

## 注意事项

- **不做运行时检查**：`Literal` 只是给类型检查器看的，运行时传入其他值不会报错（除非你自己加断言）。
- **不能用于可变默认值约束**：它约束的是"取值集合"，不是"可变性"。
- Python 3.8 之前需用 `typing_extensions.Literal`。

如果你想在**运行时**也强制校验字面量，可以配合 `assert` 或 `Enum` 使用：

```python
from enum import Enum

class Color(str, Enum):
    R = "r"
    G = "g"
    B = "b"
```

`Literal` 适合轻量标注，`Enum` 适合需要运行时行为的场景。