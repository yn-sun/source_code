import numpy as np
import torch
import re
from nas_201_api import NASBench201API as API
from matplotlib import pyplot as plt
import pickle
import random
import seaborn as sns
import pandas as pd


api = API('.pth', verbose=False)
path = ".txt"

def change(tensor):
    max_indices = np.argmax(np.abs(tensor), axis=1)
    max_index_list = list(max_indices)

    index_to_string = {
        0: 'none',
        1: 'nor_conv_3x3',
        2: 'skip_connect',
        3: 'nor_conv_1x1',
        4: "avg_pool_3x3"
    }

    selected_indices = max_index_list
    formatted_string = "|{}~0|+|{}~0|{}~1|+|{}~0|{}~1|{}~2|"
    formatted_string = formatted_string.format(
        *[index_to_string[i] for i in selected_indices[:6]] +
         [selected_indices[:6]] +
         [index_to_string[selected_indices[6]]] if len(selected_indices) > 6 else None,
        selected_indices[6] if len(selected_indices) > 6 else None
    )
    return formatted_string



def group_into_tensors(outputs, group_size=7, fill_value=None):
    tensor_list = []
    for i in range(0, len(outputs), group_size):
        group = outputs[i:i + group_size]
        while len(group) < group_size:
            group += (fill_value,)
        tensor_list.append(group)
    return tensor_list


def extract_tensors_from_file(file_path):
    tensor_pattern = re.compile(r'\[\[([^\]]+)\]\]')

    tensors = []
    tensor_all = []

    with open(file_path, 'r') as file:
        content = file.read()

        matches = tensor_pattern.findall(content)

        for match in matches:
            clean_match = match.strip()
            try:
                parsed_tensors = eval(clean_match)
                tensors.append(parsed_tensors)

                if len(tensors) == 7:
                    tensor_list = [list(item) for item in tensors]
                    tensors = torch.tensor(tensor_list)

                    tensor_all.append(tensors)
                    tensors = []

            except Exception as e:
                print(f"Error parsing tensor: {e}")

    return tensor_all

acc_cifar10 = []
tensor_all = extract_tensors_from_file(path)
max_acc = 85
max_acc_string = ""

for i, element in enumerate(tensor_all):
     element = element.tolist()
     formatted_string = change(element)
     index = api.query_index_by_arch(formatted_string)
     print(index)
     api.show(index)
     results = api.get_more_info(index, 'cifar10', None, hp='200', is_random=True)
     acc = results['test-accuracy']
     acc_cifar10.append(acc)
     if acc < max_acc:
       max_acc = acc
       max_acc_string = formatted_string
       print(max_acc)
       print(max_acc_string)


if max_acc_string:
    print(f"The maximum accuracy of {max_acc} is found with the architecture: {max_acc_string}")
    api.query_index_by_arch(max_acc_string)
    index = api.query_index_by_arch(max_acc_string)
    print(index)
    api.show(index)


