
"""

- 主 Agent：用 todo_write 维护任务列表，用 task 把任务派给从 Agent
- 从 Agent：另一个 create_agent，只能查天气/做算术，不能再派任务
- 中间件：
  - dynamic_prompt：每次调模型前把最新任务列表注入 system prompt
  - before_model：连续 3 轮没调用 todo_write，就追加一条强制提醒
  - wrap_model_call：模型调用失败自动重试 3 次

"""
from typing import Literal

from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    before_model,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import ToolRuntime
from langgraph.types import Command

# ---------- 模型：本地 Ollama ----------
MODEL = ChatOllama(
    model="qwen3.5:4b",
    base_url="http://localhost:11434",
    reasoning=False,
    num_ctx=8192,
)

PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}


# ---------- 工具：给从 Agent 用的两个简单工具 ----------
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# ---------- 任务模型与校验 ----------
class Todo(BaseModel):
    """一条任务。模型每次提交整份列表，并自己填写状态。"""

    content: str = Field(description="任务内容")
    status: Literal[
        "pending", "in_progress", "completed", "未进行", "正在进行", "完成"
    ] = Field(description="pending 未进行，in_progress 正在进行，completed 完成")


def validate_todos(todos: list) -> list[dict]:
    """整表替换，最多 20 条，只能有一个 in_progress。"""
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {
        "messages": [ToolMessage(content=text, tool_call_id=tool_call_id)],
        **state_update,
    }
    return Command(update=update)


@tool
def todo_write(todos: list[Todo], runtime: ToolRuntime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated, rounds_since_todo=0)


# ---------- 从 Agent：另一个 create_agent ----------
SUB_SYSTEM = (
    "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。"
    "你不能再派发任务。"
)

worker_agent = create_agent(
    model=MODEL,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
)


def _final_text(messages: list) -> str:
    """子智能体内部的工具过程不返回，只取最后一条没有工具调用的回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime: ToolRuntime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)
    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply(
                "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。",
                tool_call_id,
            )
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


# ---------- 主 Agent 的 State 与提示词 ----------
class DuoState(AgentState):
    todos: list[dict]
    rounds_since_todo: int


MASTER_PROMPT = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，
不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；
  结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""


# ---------- 中间件 1：动态提示词，每轮注入最新任务列表 ----------
@dynamic_prompt
def master_dynamic_prompt(request) -> str:
    todos = request.state.get("todos") or []
    return f"{MASTER_PROMPT}\n\n当前任务列表：\n{render_todos(todos)}"


# ---------- 中间件 2：连续 3 轮没更新 todo，就强制提醒 ----------
@before_model
def todo_reminder(state: DuoState, runtime) -> dict:
    rounds = (state.get("rounds_since_todo") or 0) + 1
    if rounds >= 3:
        return {
            "messages": [HumanMessage(content="<reminder>Update your todos.</reminder>")],
            "rounds_since_todo": 0,
        }
    return {"rounds_since_todo": rounds}


# ---------- 中间件 3：模型调用失败自动重试 ----------
@wrap_model_call
def retry_model(request, handler):
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"[retry] 第 {attempt + 1} 次失败：{exc}")


# ---------- 主 Agent：只用 create_agent + 中间件 ----------
master_agent = create_agent(
    model=MODEL,
    tools=[todo_write, task],
    middleware=[master_dynamic_prompt, todo_reminder, retry_model],
    state_schema=DuoState,
    system_prompt=MASTER_PROMPT,
)


def print_result(result: dict) -> None:
    print("\n" + "=" * 60)
    for message in result["messages"]:
        msg_type = getattr(message, "type", "")
        if msg_type == "human":
            print(f"\n[用户] {message.content}")
        elif msg_type == "ai":
            calls = getattr(message, "tool_calls", None)
            if calls:
                for call in calls:
                    print(f"[主 Agent 计划] {call['name']}({call['args']})")
            elif message.content:
                print(f"\n[主 Agent] {message.content}")
        elif msg_type == "tool":
            print(f"[工具返回 {message.name}] {message.content}")
    print("\n[最终任务列表]")
    print(render_todos(result.get("todos") or []))


if __name__ == "__main__":
    question = input("请输入任务（直接回车用示例）：").strip()
    if not question:
        question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"

    result = master_agent.invoke(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
            "rounds_since_todo": 0,
        }
    )
    print_result(result)
