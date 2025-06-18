#data_process.py处理数据集里面的标注文件

import os

# 设置你的标签文件夹路径
folder_path = 'E://study//大三下//深度学习//体感游戏//6.15mediapipe//mydataset//valid//labels' # 修改为你自己的路径

# 遍历所有txt文件
for filename in os.listdir(folder_path):
    if filename.endswith('.txt'):
        file_path = os.path.join(folder_path, filename)
        with open(file_path, 'r') as f:
            lines = f.readlines()

        # 提取每行的第一个数字（类别）
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts:
                new_lines.append(parts[0] + '\n')

        # 重写文件
        with open(file_path, 'w') as f:
            f.writelines(new_lines)

print("处理完成：所有txt文件中每行只保留第一个数字。")
