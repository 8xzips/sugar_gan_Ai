import asyncio
import os
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.code_executors.local import LocalCommandLineCodeExecutor
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.code_execution import PythonCodeExecutionTool


async def main() -> None:
    # Create the directory
    work_dir = Path("coding")
    work_dir.mkdir(exist_ok=True)

    # Read the DeepSeek API key from an environment variable.
    deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")

    if not deepseek_api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set. "
            "Add it to your PyCharm environment variables or Terminal."
        )

    # DeepSeek provides an OpenAI-compatible API.
    model_client = OpenAIChatCompletionClient(
        model="deepseek-v4-flash",
        base_url="https://api.deepseek.com",
        api_key=deepseek_api_key,
        temperature=0,

        extra_body={
            "thinking": {
                "type": "disabled"
            }
        },

        # AutoGen requires capability for non-OpenAI models.
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "structured_output": False,
            "family": "unknown",
        },

        # Avoid sending provider-specific message name fields.
        include_name_in_message=False,
    )

    # Allow the agent to execute generated Python code locally.
    code_executor = LocalCommandLineCodeExecutor(
        work_dir=work_dir,
        timeout=120,
    )

    code_tool = PythonCodeExecutionTool(code_executor)

    assistant = AssistantAgent(
        name="assistant",
        model_client=model_client,
        tools=[code_tool],
        reflect_on_tool_use=True,
        max_tool_iterations=5,
        system_message=(
            "You are a Python data analysis assistant. "
            "When the user asks you to analyze or visualize stock data, "
            "use PythonCodeExecutionTool to write and execute Python code. "
            "Use yfinance to download real market data and matplotlib "
            "to create charts. "
            "Do not fabricate stock data. "
            "All charts must be saved to files, and you must state the "
            "filename after completion."
        ),
    )

    task = """
    Use yfinance to download one year of stock data for NVIDIA (NVDA)
    and Tesla (TSLA).

    Requirements:
    1. Use adjusted closing prices.
    2. Normalize both stocks so their first available price equals 100.
    3. Plot both normalized price trends on the same chart.
    4. Add a title, legend, date labels, and a y-axis label.
    5. Save the chart as stock_chart.png.
    6. After executing the code, briefly summarize the performance
       of both stocks.
    """

    try:
        await Console(
            assistant.run_stream(task=task)
        )
    finally:
        await model_client.close()


if __name__ == "__main__":
    asyncio.run(main())