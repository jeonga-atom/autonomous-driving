#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist
from std_msgs.msg import Empty
import math

def clamp(x, a, b):
    return a if x < a else (b if x > b else x)

class SimpleYawHold(Node):
    """
    [기능 요약]
    - IMU 쿼터니언으로부터 헤딩 단위벡터 h_now=(hx,hy)와 fz(=2*(x*z - w*y))를 계산.
    - '플래그 토픽' 수신 시 두 가지 모드로 정렬 시작:
        1) stairs_up / stairs_down / branch  → 정면 정렬(h_ref로 정렬)
        2) wall_near                         → 좌측 90° 회전(h_now를 즉시 +90° 회전시킨 벡터로 정렬)
    - P 제어: w = -kp * sin_err (외적 z성분을 오차로 사용), 데드밴드 만족 시 정지.
    - cmd_vel 발행 방식은 기존과 동일.
    """

    def __init__(self):
        super().__init__('simple_yaw_hold')

        # ---------------- 파라미터 ----------------
        # 토픽/주기
        self.declare_parameter('imu_topic', '/imu/data')            # iahrs 라이브러리로 부터 imu값을 받는 토픽
        self.declare_parameter('cmd_vel_topic', '/cmd_vel/align')   # 속도 명령 발행
        self.declare_parameter('control_period', 0.02)              # 50 Hz
        self.declare_parameter('cruise_speed', 0.5)                 # [m/s] 플래그 없을 때 전진 속도

        # yaw 제어 (P)
        self.declare_parameter('kp', 2.0)                     # 비례 이득
        self.declare_parameter('max_ang_vel', 1.0)            # [rad/s]
        self.declare_parameter('deadband_deg', 1.0)           # [deg] (소각 근사) 1.5 -> 1.0으로 변경

        # 쿨다운
        self.declare_parameter('align_cooldown', 2.0)         # [s] 마지막 정렬 종료 후 최소 대기

        # 플래그 토픽 (임의 기본값)
        self.declare_parameter('topic_stairs_up',   '/flag/stairs_up')      # 정면 정렬 트리거
        self.declare_parameter('topic_stairs_down', '/flag/stairs_down')    # 정면 정렬 트리거
        self.declare_parameter('topic_branch',      '/flag/branch')         # 정면 정렬 트리거
        self.declare_parameter('topic_wall_near',   '/flag/wall_near')      # 좌측 90° 회전 트리거

        # ---------------- 파라미터 읽기 ----------------
        gp = self.get_parameter
        self.imu_topic = gp('imu_topic').value
        self.cmd_topic = gp('cmd_vel_topic').value
        self.Ts        = float(gp('control_period').value)
        self.v_cruise  = float(gp('cruise_speed').value)

        self.kp        = float(gp('kp').value)
        self.max_w     = float(gp('max_ang_vel').value)
        self.deadband  = 3.1415926535/180.0 * float(gp('deadband_deg').value)

        self.align_cooldown = float(gp('align_cooldown').value)

        self.topic_stairs_up   = gp('topic_stairs_up').value
        self.topic_stairs_down = gp('topic_stairs_down').value
        self.topic_branch      = gp('topic_branch').value
        self.topic_wall_near   = gp('topic_wall_near').value

        # ---------------- 상태 ----------------
        self.have_att = False              # 첫 IMU 수신 여부
        self.h_now = (1.0, 0.0)            # 현재 헤딩 (단위벡터, XY)
        self.h_ref = None                  # "정면" 기준 헤딩 (시작 시각에 캡처)

        # 정렬 중 제어용
        self.aligning = False              # 현재 정렬 중 여부
        self.h_target = None               # 목표 헤딩 벡터(정렬 대상)
        self.last_align_end_time = -1e9    # 마지막 정렬 종료 시각
        self.prev_time = 0.0

        self.align_start_delay_until = 0.0
        # ---------------- ROS I/O ----------------
        self.pub = self.create_publisher(Twist, self.cmd_topic, 10)
        self.sub_imu = self.create_subscription(Imu, self.imu_topic, self.imu_cb, qos_profile_sensor_data)

        # 플래그 구독자 (Empty 메시지로 간단 트리거)
        self.sub_up   = self.create_subscription(Empty, self.topic_stairs_up,   self.cb_flag_straight, 10)
        self.sub_down = self.create_subscription(Empty, self.topic_stairs_down, self.cb_flag_straight, 10)
        self.sub_br   = self.create_subscription(Empty, self.topic_branch,      self.cb_flag_straight, 10)
        self.sub_wall = self.create_subscription(Empty, self.topic_wall_near,   self.cb_flag_left90,   10)

        self.timer = self.create_timer(self.Ts, self.on_timer)

        self.get_logger().info("SimpleYawHold (flag-triggered) started.")

    # ---------- 시간/출력 유틸 ----------
    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def publish_stop(self):
        self.pub.publish(Twist())

    # ---------- 쿼터니언에서 헤딩/경사(삼각함수 無) ----------
    @staticmethod
    def quat_to_heading_and_fz(qx, qy, qz, qw):
        """
        회전행렬 R(q)의 첫 번째 열 f = [fx, fy, fz]^T (로봇 x축의 월드 성분).
        - fx = 1 - 2(y^2 + z^2)
        - fy = 2(xy + wz)
        - fz = 2(xz - wy)
        헤딩은 (fx, fy)를 XY로 투영한 후 정규화한 단위벡터를 사용.
        """
        n2 = qx*qx + qy*qy + qz*qz + qw*qw
        if n2 <= 0.0:
            return None, None
        n = n2 ** 0.5
        if not (0.5 < n < 2.0):
            return None, None
        x = qx/n; y = qy/n; z = qz/n; w = qw/n

        fx = 1.0 - 2.0*(y*y + z*z)
        fy = 2.0*(x*y + w*z)
        fz = 2.0*(x*z - w*y)

        s2 = fx*fx + fy*fy
        if s2 <= 1e-18:
            return None, None
        s = s2 ** 0.5
        hx, hy = fx/s, fy/s
        return (hx, hy), fz

    @staticmethod
    def sin_cos_err(h_ref, h_now):
        """헤딩 오차: 외적 z(=sin_err), 내적(=cos_err)"""
        rx, ry = h_ref; nx, ny = h_now
        sin_e = rx*ny - ry*nx
        cos_e = rx*nx + ry*ny
        # 수치 안전
        if sin_e >  1.0: sin_e =  1.0
        if sin_e < -1.0: sin_e = -1.0
        if cos_e >  1.0: cos_e =  1.0
        if cos_e < -1.0: cos_e = -1.0
        return sin_e, cos_e

    # ---------- IMU 콜백 ----------
    def imu_cb(self, msg: Imu):
        q = msg.orientation
        if (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 0.0):
            return
        if len(msg.orientation_covariance) and msg.orientation_covariance[0] == -1.0:
            return

        h, fz = self.quat_to_heading_and_fz(q.x, q.y, q.z, q.w)
        if h is None:
            return

        self.h_now = h

        if not self.have_att:
            # 시작 시점의 헤딩을 "정면" 기준으로 저장
            self.h_ref = h
            self.have_att = True
            self.prev_time = self.now_sec()
            self.get_logger().info("Baseline heading (h_ref) captured.")
            return

    # ---------- 플래그 콜백들 ----------
    # /flag/stairs_up, /flag/stairs_down, /flag/branch → 정면 정렬을 돕는 이벤트
    def cb_flag_straight(self, _msg: Empty):
        """계단 up/down, 나뭇가지 → 정면 정렬"""
        if not self.have_att:
            return
        now = self.now_sec()
        if (now - self.last_align_end_time) < self.align_cooldown:
            return
        # 목표 = 정면(h_ref)
        self.h_target = self.h_ref
        self.aligning = True
        self.align_start_delay_until = self.now_sec() + 0.10
        self.publish_stop()
        # self.get_logger().info("Trigger: straight alignment.")

    # /flag/wall_near → 좌측 90° 회전을 돕는 이벤트
    def cb_flag_left90(self, _msg: Empty):
        """벽 1.5m 이내 → 현재 헤딩 기준 정확히 좌측 90° 회전"""
        if not self.have_att:
            return
        now = self.now_sec()
        if (now - self.last_align_end_time) < self.align_cooldown:
            return

        hx, hy = self.h_now
        # 현재 헤딩의 yaw
        yaw_now = math.atan2(hy, hx)
        # 목표 yaw = 현재 + 90° (라디안)
        yaw_target = yaw_now + math.pi / 2.0
        # 단위 벡터로 변환
        self.h_target = (math.cos(yaw_target), math.sin(yaw_target))

        self.aligning = True
        # 정지 한번 + 0.10s 대기 후 회전 시작
        self.align_start_delay_until = self.now_sec() + 0.10
        self.publish_stop()
        # self.get_logger().info("Trigger: turn left 90°.")

    # ---------- 주기 제어 ----------
    def on_timer(self):
        if not self.have_att:
            return

        now = self.now_sec()
        dt = now - self.prev_time
        self.prev_time = now
        if dt <= 0.0:
            dt = self.Ts

        if self.aligning and self.h_target is not None and now < self.align_start_delay_until:
            self.publish_stop()
            return

        # 정렬 중이면 폐루프 P 제어 수행
        if self.aligning and self.h_target is not None:
            sin_e, cos_e = self.sin_cos_err(self.h_target, self.h_now)

            # 데드밴드 만족 → 정렬 종료
            if abs(sin_e) <= self.deadband and cos_e >= 1.0 - 0.5*(self.deadband**2):
                self.publish_stop()
                self.aligning = False
                self.last_align_end_time = now
                # 정렬이 끝난 뒤 현재 헤딩을 새 기준으로 채택 (드리프트 완화)
                self.h_ref = self.h_now
                self.h_target = None
                return

            # P 제어 회전 명령 (부호는 기존 '반대로 돌던' 문제 해결 버전)
            w = -self.kp * sin_e
            # 목표 근처에서는 더 낮은 회전속도 상한을 적용(부드러운 감속)
            angle_err = abs(sin_e)                       # sin_e ~ 소각 근사의 각도오차
            near_thresh = math.radians(15.0)             # 근거리 판정(약 15도)
            max_w_near = min(self.max_w, 0.35)           # 근거리 최대 회전속도(예: 0.35 rad/s)
            curr_max_w = max_w_near if angle_err < near_thresh else self.max_w
            w = clamp(w, -curr_max_w, curr_max_w)

            t = Twist()
            t.angular.z = w
            t.linear.x = 0.0   # ★ 중요: 정렬(또는 90° 회전) 중엔 전진하지 않음
            self.pub.publish(t)
            return

        # ===== 평상시: 정렬 OFF → 전진 유지 =====
        t = Twist()
        t.linear.x = self.v_cruise     # 기본 전진 속도
        t.angular.z = 0.0
        self.pub.publish(t)

def main(args=None):
    rclpy.init(args=args)
    node = SimpleYawHold()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
