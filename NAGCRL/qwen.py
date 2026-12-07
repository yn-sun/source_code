import os
from openai import OpenAI

client = OpenAI(
    # 若没有配置环境变量，请用百炼API Key将下行替换为：api_key="sk-xxx",
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
completion = client.chat.completions.create(
    model="qwen-plus",
    messages=[
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': '你是谁？'}],
)


print(completion.model_dump_json())


'''
已知一架飞机的参数如下：
翼展: 35.8 米，长度: 39.5 米，起飞重量: 64000 千克，发动机数量: 2 个，推力: 120 千牛。
那么这架飞机的动力参数为：
最大速度: 920 km/h，巡航速度: 850 km/h，爬升率: 14.2 m/s，航程: 2800 km。
---
已知一架飞机的参数如下：
翼展: 27.6 米，长度: 33.2 米，起飞重量: 51000 千克，发动机数量: 2 个，推力: 105 千牛。
那么这架飞机的动力参数为：

{"instruction": "给定输入参数，预测对应动力参数。",
 "input": "wingspan: 34.5, length: 40.0, weight: 70000, engine_count: 2, thrust: 130",
 "output": "max_speed: 950, cruise_speed: 880, climb_rate: 15.0, range: 3100"}


'''

