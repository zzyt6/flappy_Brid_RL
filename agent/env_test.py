import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.wrapped_flappy_brid import GameState
import random
import cv2
import numpy as np

def show_image(image_data, window_name="Flappy Bird"):
    """
    显示处理后的图像
    image_data: shape (1, 84, 84), 值范围 0-1
    """
    # 去掉第一个维度，变成 (84, 84)
    img = image_data[0]
    # 转换为 0-255 的 uint8 格式
    img = (img * 255).astype(np.uint8)
    # 放大显示，便于观看
    img = cv2.resize(img, (336, 336), interpolation=cv2.INTER_NEAREST)
    cv2.imshow(window_name, img)
    cv2.waitKey(1)  # 等待1ms，让窗口刷新

game_state = GameState()
for i in range(10):
    # frame_step 需要 [不动, 拍翅膀] 格式
    # [1, 0] 表示不动，[0, 1] 表示拍翅膀
    if random.randint(0, 1) == 1:
        action = [0, 1]  # 拍翅膀
    else:
        action = [1, 0]  # 不动
    image_data, reward, terminal = game_state.frame_step(action)
    show_image(image_data)

image_data = game_state.reset(return_frame=True)
show_image(image_data)

for i in range(200):
    # frame_step 需要 [不动, 拍翅膀] 格式
    # [1, 0] 表示不动，[0, 1] 表示拍翅膀
    if random.randint(0, 1) == 1:
        action = [0, 1]  # 拍翅膀
        print("flap")
    else:
        action = [1, 0]  # 不动
        print("do nothing")
    image_data, reward, terminal = game_state.frame_step(action)
    show_image(image_data)
    print(f"Score: {game_state.score}, Reward: {reward}, Terminal: {terminal}")

# 关闭窗口
cv2.destroyAllWindows()
