#mouse control.py用食指控制鼠标，用于游戏开始界面

import cv2
import mediapipe as mp
import pyautogui
import time
import math

# 初始化 MediaPipe 手部检测
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# 获取屏幕分辨率
screen_w, screen_h = pyautogui.size()

# 记录上一次点击的时间，防止连续点击
last_click_time = 0

# 打开摄像头
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 水平翻转，符合镜像操作
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 处理手部关键点
    keypoints = hands.process(rgb_frame)

    if keypoints.multi_hand_landmarks:
        for hand_landmarks in keypoints.multi_hand_landmarks:
            # 获取食指和中指的指尖坐标
            index_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_finger_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]

            # 转换为屏幕坐标
            index_x, index_y = int(index_finger_tip.x * w), int(index_finger_tip.y * h)
            screen_x = int(index_finger_tip.x * screen_w)
            screen_y = int(index_finger_tip.y * screen_h)

            # 让鼠标跟随食指移动
            pyautogui.moveTo(screen_x, screen_y, duration=0.1)

            # 计算食指和中指之间的距离
            middle_x, middle_y = int(middle_finger_tip.x * w), int(middle_finger_tip.y * h)
            distance = math.sqrt((middle_x - index_x) ** 2 + (middle_y - index_y) ** 2)

            # 显示指尖位置
            cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), -1)  # 绿色（食指）
            cv2.circle(frame, (middle_x, middle_y), 10, (255, 0, 0), -1)  # 蓝色（中指）

            # 显示距离
            cv2.putText(frame, f"Dist: {int(distance)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            # 当距离小于 30 像素时，模拟鼠标点击
            #即使你的食指和中指一直靠在一起（保持小距离），程序也不会疯狂地连点，每0.5秒才最多点一次。
            if distance < 30:
                current_time = time.time()
                if current_time - last_click_time > 0.5:  # 防止多次点击
                    pyautogui.click()
                    last_click_time = current_time
                    print("Mouse Clicked!")

    # 显示摄像头画面
    cv2.imshow("Mouse Control", frame)

    # 按 'q' 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()