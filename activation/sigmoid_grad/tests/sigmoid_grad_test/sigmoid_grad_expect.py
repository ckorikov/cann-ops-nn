import numpy as np

def sigmoid_grad(x, y):
    """计算Sigmoid梯度的期望值"""
    sigmoid = 1 / (1 + np.exp(-x))
    z = y * sigmoid * (1 - sigmoid)
    return [z]  # 输出必须包装在列表中
