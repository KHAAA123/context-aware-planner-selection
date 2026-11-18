#!/usr/bin/env python3
"""Lái robot kiểu GIỮ PHÍM THÌ CHẠY, NHẢ PHÍM THÌ DỪNG (cửa sổ nhỏ, cần click vào cửa sổ để nhận phím).

    W / ↑   tiến          S / ↓   lùi
    A / ←   quay trái     D / →   quay phải      (giữ W + A để vừa tiến vừa rẽ)
    1 .. 5  mức tốc độ (1 chậm nhất, 5 nhanh nhất)  Space: dừng ngay
Có giới hạn gia tốc để robot tăng/giảm tốc mượt (giúp bản đồ SLAM sạch hơn).
Rời khỏi cửa sổ (mất focus) thì robot dừng.

    python3 scripts/teleop_hold.py [--topic /cmd_vel]
"""
import argparse
import time
import tkinter as tk

import rclpy
from geometry_msgs.msg import Twist

# (tốc độ thẳng m/s, tốc độ quay rad/s); plugin diff_drive trong Gazebo không chặn tốc độ.
# Mức 3 gần v_max 0.7 m/s của robot giao thuốc; mức 4, 5 chỉ để chạy nhanh qua hành lang dài khi quét bản đồ.
# Tốc độ quay giữ vừa phải vì quay nhanh làm SLAM lệch.
LEVELS = {1: (0.15, 0.40), 2: (0.35, 0.70), 3: (0.60, 1.00), 4: (0.80, 1.20), 5: (1.00, 1.50)}
ACC_LIN, ACC_ANG = 0.4, 2.0          # m/s² (= a_max của robot giao thuốc), rad/s²
RATE_HZ = 20
RELEASE_DELAY = 0.06                 # s: lọc cặp nhả/nhấn giả do tự lặp phím của X11
KEYS = {'w': 'fwd', 'up': 'fwd', 's': 'back', 'down': 'back',
        'a': 'left', 'left': 'left', 'd': 'right', 'right': 'right'}


def ramp(cur, target, step):
    return min(cur + step, target) if target > cur else max(cur - step, target)


class Teleop:
    def __init__(self, topic):
        rclpy.init()
        self.node = rclpy.create_node('teleop_hold')
        self.pub = self.node.create_publisher(Twist, topic, 10)
        self.pressed = {}      # hành động -> thời điểm nhấn gần nhất
        self.released = {}     # hành động -> thời điểm nhả gần nhất
        self.level = 2
        self.v = self.w = 0.0
        self.root = tk.Tk()
        self.root.title('Lái robot - giữ phím để chạy')
        self.root.geometry('420x230')
        self.root.configure(bg='#15212C')
        self.info = tk.Label(self.root, justify='left', font=('DejaVu Sans Mono', 12),
                             fg='#E6ECEF', bg='#15212C', anchor='w')
        self.info.pack(fill='both', expand=True, padx=14, pady=12)
        self.root.bind('<KeyPress>', self.on_press)
        self.root.bind('<KeyRelease>', self.on_release)
        self.root.bind('<FocusOut>', lambda e: self.stop_all())
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(int(1000 / RATE_HZ), self.tick)

    def on_press(self, e):
        k = e.keysym.lower()
        if k in KEYS:
            self.pressed[KEYS[k]] = time.monotonic()
        elif k in ('1', '2', '3', '4', '5'):
            self.level = int(k)
        elif k == 'space':
            self.stop_all(hard=True)

    def on_release(self, e):
        k = e.keysym.lower()
        if k in KEYS:
            self.released[KEYS[k]] = time.monotonic()

    def held(self, action, now):
        p = self.pressed.get(action)
        if p is None:
            return False
        r = self.released.get(action, 0.0)
        return r <= p or now - r < RELEASE_DELAY

    def stop_all(self, hard=False):
        self.pressed.clear()
        self.released.clear()
        if hard:
            self.v = self.w = 0.0

    def tick(self):
        now = time.monotonic()
        lin, ang = LEVELS[self.level]
        tv = (lin if self.held('fwd', now) else 0.0) - (lin if self.held('back', now) else 0.0)
        tw = (ang if self.held('left', now) else 0.0) - (ang if self.held('right', now) else 0.0)
        dt = 1.0 / RATE_HZ
        self.v = ramp(self.v, tv, ACC_LIN * dt)
        self.w = ramp(self.w, tw, ACC_ANG * dt)
        msg = Twist()
        msg.linear.x, msg.angular.z = self.v, self.w
        self.pub.publish(msg)
        rclpy.spin_once(self.node, timeout_sec=0.0)
        self.info.config(text=(
            'Click vào cửa sổ này rồi GIỮ phím:\n'
            '  W/↑ tiến   S/↓ lùi   A/← trái   D/→ phải\n'
            '  1..5: tốc độ    Space: dừng ngay\n\n'
            f'Mức tốc độ: {self.level}  (tối đa {lin:.2f} m/s, {ang:.2f} rad/s)\n'
            f'Hiện tại:   v = {self.v:+.2f} m/s   w = {self.w:+.2f} rad/s'))
        self.root.after(int(1000 / RATE_HZ), self.tick)

    def close(self):
        self.pub.publish(Twist())
        self.node.destroy_node()
        rclpy.shutdown()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--topic', default='/cmd_vel')
    args = ap.parse_args()
    Teleop(args.topic).root.mainloop()


if __name__ == '__main__':
    main()
