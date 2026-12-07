import os
import glob
import re
import json

def parse_variables_line(line):
    """
    从类似：
      VARIABLES= "Angle of attack(α)", "Lift coefficient(CL)", ...
    中提取每个双引号内的名称列表。
    """
    return re.findall(r'"([^"]+)"', line)

def normalize_name(name):
    """
    将变量名称转换为 Python 风格的 key：
      - 去掉括号及其中内容
      - 非字母数字处替换为下划线
      - 转小写，去掉首尾下划线
    例如 "Angle of attack(α)" -> "angle_of_attack"
    """
    s = re.sub(r'\(.*?\)', '', name)
    s = re.sub(r'[^0-9a-zA-Z]+', '_', s)
    return s.strip('_').lower()

def process_file(filepath):
    """
    处理单个 .bat 文件，返回 [{'input': {...}, 'output': {...}}, ...]
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = [l.rstrip() for l in f.readlines()]

    # 假定第三行为 VARIABLES=…，第四行为 ZONE=…，从第五行开始是数据
    var_line = lines[2]
    raw_names = parse_variables_line(var_line)
    keys = [normalize_name(n) for n in raw_names]

    # 要做 output 的原始名称关键词
    output_keywords = ["Lift coefficient", "Drag coefficient"]

    results = []
    for data_line in lines[4:]:
        if not data_line.strip():
            continue
        # 支持 Fortran 科学计数法 D->E
        parts = data_line.strip().split()
        values = [float(p.replace('D', 'E')) for p in parts]
        row = dict(zip(keys, values))

        # 分割 input / output
        output_dict = {}
        input_dict = {}
        for raw, key in zip(raw_names, keys):
            if any(kw in raw for kw in output_keywords):
                output_dict[raw] = row[key]
            else:
                input_dict[raw] = row[key]

        results.append({
            "input": input_dict,
            "output": output_dict
        })

    return results

def main():
    input_dir = "/home/xiejr/611/Experimental/"   # ← 修改为你的文件夹路径
    output_json = "/home/xiejr/611/aggregated_data.json"    # ← 输出文件名

    all_entries = []
    for filepath in glob.glob(os.path.join(input_dir, "*.dat")):
        print(f"Processing {os.path.basename(filepath)}...")
        all_entries.extend(process_file(filepath))

    # 写入 JSON
    with open(output_json, 'w', encoding='utf-8') as fw:
        json.dump(all_entries, fw, indent=2, ensure_ascii=False)

    print(f"Done! 共写入 {len(all_entries)} 条记录到 {output_json}")

if __name__ == "__main__":
    main()
