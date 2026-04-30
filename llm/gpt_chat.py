from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import re
import json

load_dotenv()

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.8)

def extract_json(text: str):
    text = text.strip()

    # 去掉 ```json ... ```
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]

    return json.loads(text)

def model(system_prompt, user_prompt, **kwargs):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", user_prompt)
    ])

    chain = prompt | llm
    response = chain.invoke(kwargs).content

    try:
        return json.loads(response)
    except:
        return {"raw_output": response}

def model_use_tool(system_prompt, user_prompt, tools, **kwargs):

    if kwargs:
        user_prompt = user_prompt.format(**kwargs)

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    print(f"输入: {user_prompt}")

    res = agent.invoke(
        {"messages": [{"role": "user", "content": user_prompt}]}
    )

    messages = res["messages"]

    final_msg = None
    for m in reversed(messages):
        if hasattr(m, "content") and m.content:
            final_msg = m
            break

    if final_msg is None:
        return {"error": "no valid output"}

    return safe_extract_json(final_msg.content)

def safe_extract_json(text: str):

    text = text.strip()

    # 1. 直接解析
    try:
        return json.loads(text)
    except:
        pass

    # 2. ```json 包裹
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass

    # 3. 提取第一个大括号 JSON
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass

    return {"raw_output": text}