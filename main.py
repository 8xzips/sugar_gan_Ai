# Single AI Agent
import asyncio
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.code_execution import PythonCodeExecutionTool


async def main() -> None:

    work_dir = Path("coding")
    work_dir.mkdir(exist_ok=True)

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        temperature=0,
    )

    # Agent generate code in local env
    code_executor = LocalCommandLineCodeExecutor(
        work_dir=work_dir,
        timeout=120,
    )

    code_tool = PythonCodeExecutionTool(code_executor)

    # Create AssistantAgent
    assistant = AssistantAgent(
        name="assistant",
        model_client=model_client,
        tools=[code_tool],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are a Python data analysis assistant. "
            "When the user asks you to analyze or visualize stock data, use "
            "PythonCodeExecutionTool to write and execute Python code. "
            "Use yfinance to download real market data and matplotlib to create charts. "
            "Do not fabricate stock data. "
            "All charts must be saved to files, and you must state the filename after completion."
        ),
    )

    task = """
    Use yfinance to download one year of stock data for NVIDIA (NVDA) and Tesla (TSLA).

    Requirements:
    1. Use adjusted closing prices.
    2. Normalize both stocks so that their first available price equals 100 for easier comparison.
    3. Plot both normalized price trends on the same chart.
    4. Add a title, legend, date labels, and a y-axis label.
    5. Save the chart as stock_chart.png.
    6. After executing the code, briefly summarize the performance of both stocks.
    """

    try:
        await Console(
            assistant.run_stream(task=task)
        )
    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())

