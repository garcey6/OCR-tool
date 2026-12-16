# -*- coding: utf-8 -*-
"""离线自检：不弹窗，用合成图片跑一遍识别流水线，验证依赖与算法链路"""
import statistics
import sys
import time
from PIL import Image, ImageDraw, ImageFont
import ocr

# 合成一张带中英文的图，模拟截图内容
img = Image.new("RGB", (900, 260), "white")
d = ImageDraw.Draw(img)
font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 30)
d.text((30, 40), "屏幕识别工具 自检通过", fill="black", font=font)
d.text((30, 110), "DeepSeek Harness OCR", fill="black", font=font)
d.text((30, 180), "画面变化时识别", fill="black", font=font)

t0 = time.perf_counter()
lines = ocr.recognize(img)
dt = time.perf_counter() - t0

print("耗时: %.2fs" % dt)
print("识别到 %d 行:" % len(lines))
for line in lines:
    print("  ", line)

assert lines, "识别结果为空"
joined = "".join(lines)
assert "自检通过" in joined, "中文识别失败: %r" % joined
print("PIPELINE OK")


def benchmark():
    """固定 3 行、6 种字号、4 组灰度，方便在同一台机器上比较改动前后。"""
    expected = ["屏幕识别工具 自动捕获", "订单编号 20261216", "Open File 12345"]

    def sample(size, bg="white", fg="#202020"):
        image = Image.new("RGB", (450, 160), bg)
        draw = ImageDraw.Draw(image)
        face = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
        for i, text in enumerate(expected):
            draw.text((18, 8 + i * 47), text, font=face, fill=fg)
        return image

    for label, bg, fg in [("普通", 255, 32), ("深色", 28, 237),
                          ("浅灰", 255, 220), ("暗灰", 28, 50)]:
        matched = 0
        for size in (10, 12, 14, 16, 20, 26):
            # 对同一份字形做灰度映射，让各组抗锯齿边缘一致。
            gray = sample(size).convert("L").point(
                lambda x: int(fg + (bg - fg) * max(0, x - 32) / 223))
            actual = ocr.recognize(gray.convert("RGB"))
            matched += sum(a.replace(" ", "") == b.replace(" ", "")
                           for a, b in zip(actual, expected))
        print(f"{label} · 按行对齐，忽略空格：{matched}/18")

    for image in (sample(14, "#1c2029", "#edeff2"), sample(20).resize((900, 320))):
        ocr.recognize(image)
        times = []
        for _ in range(10):
            start = time.perf_counter()
            ocr.recognize(image)
            times.append((time.perf_counter() - start) * 1000)
        print(f"{image.size} · 预热后 10 次识别中位数：{statistics.median(times):.1f} ms")


if "--benchmark" in sys.argv:
    benchmark()
