#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
draw_mnist_digit.py
-------------------
A tiny interactive drawing tool that lets you hand‑draw a 28×28 grayscale digit.
The canvas is shown in a larger window for comfortable drawing,
and the final image is saved as a 28×28 PNG file (digit.png) and printed as a NumPy array.
"""

import pygame
import numpy as np
from PIL import Image
import sys

# ------------------------------------------------------------
# 配置参数
# ------------------------------------------------------------
CANVAS_SIZE = 28                     # MNIST 原始尺寸
SCALE = 15                           # 放大倍数（画布显示大小 = CANVAS_SIZE * SCALE）
BRUSH_RADIUS = 2                     # 画笔半径（在原始 28×28 坐标系中）
BG_COLOR = (255, 255, 255)           # 背景颜色（白色）
FG_COLOR = (0, 0, 0)                 # 前景颜色（黑色）
SAVE_PATH = "digit.png"              # 保存路径

# ------------------------------------------------------------
# 初始化 pygame
# ------------------------------------------------------------
pygame.init()
display = pygame.display.set_mode((CANVAS_SIZE * SCALE, CANVAS_SIZE * SCALE))
pygame.display.set_caption("Draw a 28×28 digit (press Enter to save, Esc to quit)")

# 创建一个 28×28 的数组，初始全白（255）
canvas = np.full((CANVAS_SIZE, CANVAS_SIZE), 255, dtype=np.uint8)

# ------------------------------------------------------------
# 辅助函数
# ------------------------------------------------------------
def draw_pixel(x, y):
    """在 canvas 上绘制一个圆形笔触（半径 BRUSH_RADIUS）"""
    for i in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
        for j in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
            if i*i + j*j <= BRUSH_RADIUS*BRUSH_RADIUS:
                nx, ny = x + i, y + j
                if 0 <= nx < CANVAS_SIZE and 0 <= ny < CANVAS_SIZE:
                    canvas[ny, nx] = 0   # 黑色

def render():
    """把 canvas 放大后绘制到 pygame 窗口"""
    # 先把 canvas 转为 Surface
    surf = pygame.surfarray.make_surface(canvas.swapaxes(0, 1))  # pygame 需要 (w,h)
    # 放大
    scaled = pygame.transform.scale(surf, (CANVAS_SIZE * SCALE, CANVAS_SIZE * SCALE))
    display.blit(scaled, (0, 0))
    pygame.display.flip()

def save_image():
    """保存为 PNG 并打印 numpy 数组"""
    # 使用 PIL 保存（自动转成灰度图）
    img = Image.fromarray(canvas, mode='L')
    img.save(SAVE_PATH)
    print(f"\nImage saved to: {SAVE_PATH}")
    print("NumPy array (shape 28×28):")
    print(canvas)

# ------------------------------------------------------------
# 主循环
# ------------------------------------------------------------
def main():
    drawing = False
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:   # 回车保存
                    save_image()
                elif event.key == pygame.K_ESCAPE: # Esc 退出
                    pygame.quit()
                    sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                drawing = True
            elif event.type == pygame.MOUSEBUTTONUP:
                drawing = False
            elif event.type == pygame.MOUSEMOTION and drawing:
                # 将鼠标坐标映射到 28×28 网格
                mx, my = event.pos
                cx = mx // SCALE
                cy = my // SCALE
                if 0 <= cx < CANVAS_SIZE and 0 <= cy < CANVAS_SIZE:
                    draw_pixel(cx, cy)

        # 实时渲染
        render()

if __name__ == "__main__":
    main()