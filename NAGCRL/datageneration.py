import random
import json
import re
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
model_path = "/home/xiejr/611/sft_qwen1.5_merged/"

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16
)
model.eval()


def generate_random_input():
    return {
        "Angle of attack(α)": round(random.uniform(-5.0, 15.0), 3),
        "Normal force coefficient(CN)": round(random.uniform(-0.05, 0.2), 6),
        "Axial force coefficient(CA)": round(random.uniform(0.0, 0.02), 6),
        "Pitching moment coefficient(Cm)": round(random.uniform(-0.05, 0.05), 6),
        "Ma": round(random.uniform(0.1, 2.0), 2),
        "β": round(random.uniform(-5.0, 5.0), 2),
    }

def build_prompt(param_dict):
    param_str = json.dumps(param_dict, ensure_ascii=False)
    return f"你是一名飞行器气动参数设计师，给你提供飞行器的相关参数，需要你按照输入的飞行器参数给出Lift coefficient(CL)和Drag coefficient(CD)\n输入参数: {param_str}"


def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=100, do_sample=False)
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)


    match = re.search(r'\"Lift coefficient\(CL\)\"\s*:\s*(-?\d+\.\d+).*?\"Drag coefficient\(CD\)\"\s*:\s*(-?\d+\.\d+)', text)
    if match:
        return {
            "Lift coefficient(CL)": float(match.group(1)),
            "Drag coefficient(CD)": float(match.group(2)),
            "raw_output": text
        }
    else:
        return {
            "Lift coefficient(CL)": None,
            "Drag coefficient(CD)": None,
            "raw_output": text
        }


generated_dataset = []
num_samples = 5000

for _ in range(num_samples):
    input_params = generate_random_input()
    prompt = build_prompt(input_params)
    response = generate_response(prompt)

    generated_dataset.append({
        "input": input_params,
        "output": {
            "Lift coefficient(CL)": response["Lift coefficient(CL)"],
            "Drag coefficient(CD)": response["Drag coefficient(CD)"]
        },
        "raw_output": response["raw_output"]
    })


with open("generated_data.json", "w", encoding="utf-8") as f:
    json.dump(generated_dataset, f, indent=2, ensure_ascii=False)
