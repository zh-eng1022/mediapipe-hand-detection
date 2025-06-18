#mediapipe_train.py用于训练模型，并且给出模型性能指标

import os
import cv2
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import mediapipe as mp
import pandas as pd
from collections import Counter
import joblib

def imread_unicode(path):
    with open(path, 'rb') as f:
        img_data = f.read()
    image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
    return image

def extract_hand_keypoints(image_path):
    image = imread_unicode(image_path)
    if image is None:
        print(f"无法读取图像: {image_path}")
        return None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        keypoints = []
        for lm in results.multi_hand_landmarks[0].landmark:
            keypoints.extend([lm.x, lm.y, lm.z])
        return keypoints
    else:
        return None

def load_dataset(subdir):
    images_dir = os.path.join(base_path, subdir, 'images')
    labels_dir = os.path.join(base_path, subdir, 'labels')

    X, y = [], []
    failed = 0

    for filename in os.listdir(images_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            image_path = os.path.join(images_dir, filename)
            label_path = os.path.join(labels_dir, os.path.splitext(filename)[0] + '.txt')

            keypoints = extract_hand_keypoints(image_path)
            if keypoints is None:
                failed += 1
                continue

            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    label = f.readline().strip()
                    if label.isdigit():
                        X.append(keypoints)
                        y.append(int(label))
                    else:
                        print(f"标签不是数字: {label_path}")
            else:
                print(f"缺失标签文件: {label_path}")

    print(f"[{subdir}] 加载完成，样本数: {len(X)}，失败图像数: {failed}")
    return np.array(X), np.array(y)

if __name__ == "__main__":
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)

    base_path = "E:/study/大三下/深度学习/体感游戏/6.15mediapipe/mydataset"

    X_train, y_train = load_dataset('train')
    X_valid, y_valid = load_dataset('valid')
    X_test, y_test = load_dataset('test')

    if len(X_train) == 0:
        print("没有可用的训练样本，请检查图像和标签文件")
        hands.close()
        exit()

    print("开始训练 MLP 模型...")
    model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=42)
    model.fit(X_train, y_train)

    y_pred_valid = model.predict(X_valid)
    valid_acc = accuracy_score(y_valid, y_pred_valid)
    print(f"验证集准确率: {valid_acc:.3f}")

    y_pred_test = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    print(f"测试集准确率: {test_acc:.3f}")

    # 用验证集计算评估指标
    classes = sorted(set(y_train))
    valid_counts = Counter(y_valid)

    results = []

    precision_all = precision_score(y_valid, y_pred_valid, average='macro', zero_division=0)
    recall_all = recall_score(y_valid, y_pred_valid, average='macro', zero_division=0)
    total_samples = len(y_valid)

    results.append({
        "Class": "all",
        "Images": total_samples,
        "Instances": total_samples,
        "Box(P)": round(precision_all, 3),
        "R": round(recall_all, 3),
    })

    for c in classes:
        y_true_bin = [1 if label == c else 0 for label in y_valid]
        y_pred_bin = [1 if label == c else 0 for label in y_pred_valid]

        precision = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)

        results.append({
            "Class": str(c),
            "Images": valid_counts[c],
            "Instances": valid_counts[c],
            "Box(P)": round(precision, 3),
            "R": round(recall, 3),
        })

    df = pd.DataFrame(results)
    print("\n验证集分类性能指标表:")
    print(df)

    save_path = os.path.join(base_path, "mediapipe_valid_metrics.xlsx")
    df.to_excel(save_path, index=False)
    print(f"\n评估结果已保存到: {save_path}")

    hands.close()
    
model_save_path = os.path.join(base_path, "mlp_model.pkl")
joblib.dump(model, model_save_path)
print(f"模型已保存到: {model_save_path}")