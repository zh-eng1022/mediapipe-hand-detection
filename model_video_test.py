#model_video_test.py使用预训练模型在实时视频流检测

import cv2
import numpy as np
import mediapipe as mp
import joblib

# 加载模型
model_path = "E:/study/大三下/深度学习/体感游戏/6.15mediapipe/mydataset/mlp_model.pkl"
model = joblib.load(model_path)

# 类别映射（根据你的数据集标签自行调整）
label_map = {
    0: "slide",
    1: "jump",
    2: "left",
    3: "right",
    4: "left lean",
    5: "right lean"
}

# 初始化 MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

# 打开摄像头
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    image = cv2.flip(frame, 1)  # 镜像
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_image)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # 提取关键点
            keypoints = []
            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

            # 判断关键点数量，模型需要21点 × 3 = 63维输入
            if len(keypoints) == 63:
                prediction = model.predict([keypoints])[0]
                gesture = label_map.get(prediction, "Unknown")

                # 显示预测
                cv2.putText(image, f"Gesture: {gesture}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # 绘制手部关键点
            mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow('Real-Time Hand Gesture', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()
hands.close()
