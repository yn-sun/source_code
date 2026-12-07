import json
# 固定的 instruction 文本
INSTRUCTION = (
    "你是一名飞行器气动参数设计师，给你提供飞行器的相关参数，需要你按照输入的飞行器参数给出Lift coefficient(CL)和Drag coefficient(CD)\n"
    "输出格式要求为json，json格式要求: {\"Lift coefficient(CL)：xxx Drag coefficient(CD)：xxx\"}"
)



def main():
    file_name = '/home/xiejr/dataset/init_611_data.json'
    output_file = '/home/xiejr/dataset/init_611_data_convert.json'



    with open(file_name, "r", encoding="utf-8") as f:
        data = json.load(f)

    converted_data = []
    for d in data:
        converted_data.append({'prompt':INSTRUCTION,'input':d['input'],'output':d['output']})

    processed = []
    for sample in converted_data:
        instruction = sample["prompt"].split("\n")[0]
        input_text = "\n".join([f"{k}: {v}" for k, v in sample["input"].items()])
        output_text = json.dumps(sample["output"], indent=2, ensure_ascii=False)

        processed.append({
            "instruction": instruction,
            "input": input_text,
            "output": output_text
        })


    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False, indent=2)

    with open(output_file, "r", encoding="utf-8") as f:
        datas = json.load(f)
        for data in datas:
            print(data)




if __name__ == "__main__":
    main()

