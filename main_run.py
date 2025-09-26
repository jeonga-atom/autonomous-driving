#!/usr/bin/env python3
# main_run.py

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float32, Empty
from sensor_msgs.msg import Imu

def clamp(x, a, b):
    return a if x < a else (b if x > b else x)

class MainRun(Node):
    """
    - get_distance_scan.py 가 퍼블리시한 정면거리(Float32)를 받아 1.5m 이하일 때 /flag/wall_near 발행
    - iahrs의 IMU를 받아 피치 변화(경사 진입/복귀)를 감지하고, 평지 안정화 시 계단 정렬 플래그 발행
      * 오르막(+) → /flag/stairs_up
      * 내리막(-) → /flag/stairs_down
    """

    def __init__(self):
        super().__init__('main_run')

        # ---------------- 파라미터 ----------------
        #=============== 구독하는 토픽 이름 ===============
        self.declare_parameter('front_distance_topic', '/perception/front_distance') # get_distance_scan 벽의 거리를 받는 토픽
        self.declare_parameter('imu_topic', '/imu/data') # iahrs 라이브러리로 부터 imu값을 받는 토픽

        # 벽 임계/쿨다운
        self.declare_parameter('wall_threshold_m', 0.5)  # 정면 거리가 1.5 m 이하이면 "벽이 가까이 있다"라고 판정
        self.declare_parameter('wall_cooldown_s', 2.0)    # 벽 플래그 쿨다운, 한번 /flag/wall_near를 발행하면 최소 1초는 또 안 보냄

        # 피치 기반 계단 판단 파라미터
        # (fz≈sin(pitch)를 사용: 진입/이탈 임계는 '도'로 지정)
        self.declare_parameter('pitch_enter_deg', 5.0)    # 이 값 이상이면 경사 진입(경사 판단)
        self.declare_parameter('pitch_flat_deg', 1.0)     # 이 값 이하로 내려오면 평지(경사 판단 해제)
        self.declare_parameter('flat_hold_sec', 0.4)      # 평지 후보 유지 시간(s, 이 시간 이상이면 안정화로 간주)
        self.declare_parameter('stairs_cooldown_s', 2.0)  # 정렬 트리거 쿨다운, 계단 정렬 신호를 한번 보냈으면 최소 2초는 또 안 보냄

        #============= imu_to_cmd_vel로 보낼 출력 플래그 토픽 ==============
        self.declare_parameter('topic_flag_wall', '/flag/wall_near')            # 벽 근접 초픽 
        self.declare_parameter('topic_flag_stairs_up', '/flag/stairs_up')       # 오르막 플래그 토픽
        self.declare_parameter('topic_flag_stairs_down', '/flag/stairs_down')   # 내리막 플래그 토픽

        gp = self.get_parameter
        self.front_distance_topic = gp('front_distance_topic').value
        self.imu_topic            = gp('imu_topic').value

        self.wall_th_m      = float(gp('wall_threshold_m').value)
        self.wall_cooldown  = float(gp('wall_cooldown_s').value)

        self.pitch_enter    = math.radians(float(gp('pitch_enter_deg').value))
        self.pitch_flat     = math.radians(float(gp('pitch_flat_deg').value))
        self.flat_hold_s    = float(gp('flat_hold_sec').value)
        self.stairs_cooldown = float(gp('stairs_cooldown_s').value)

        self.topic_flag_wall       = gp('topic_flag_wall').value
        self.topic_flag_stairs_up  = gp('topic_flag_stairs_up').value
        self.topic_flag_stairs_down= gp('topic_flag_stairs_down').value

        # ---------------- 상태 ----------------
        # 벽 내부 상태 초기화
        self.last_front_distance = None
        self.last_wall_trig_time = -1e9

        # 계단(피치 값을 받아 판단) 상태 초기화
        self.have_att = False
        self.fz_now = 0.0
        self.pitch_now = 0.0  # 추정 피치(라디안): asin(fz)
        self.saw_incline = False
        self.incline_sign = 0     # +1 오르막, -1 내리막
        self.on_flat_since = None
        self.last_stairs_trig_time = -1e9

        # ---------------- ROS I/O ----------------
        # 구독
        self.sub_front = self.create_subscription(
            Float32, self.front_distance_topic, self.cb_front_distance,
            QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=10)
        )
        self.sub_imu = self.create_subscription(Imu, self.imu_topic, self.cb_imu, qos_profile_sensor_data)

        # 퍼블리셔 (플래그는 Reliable 권장)
        qos_flag = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                              history=HistoryPolicy.KEEP_LAST, depth=10)
        self.pub_wall  = self.create_publisher(Empty, self.topic_flag_wall, qos_flag)
        self.pub_sup   = self.create_publisher(Empty, self.topic_flag_stairs_up, qos_flag)
        self.pub_sdown = self.create_publisher(Empty, self.topic_flag_stairs_down, qos_flag)

        self.get_logger().info(
            f"\n[main_run] front:{self.front_distance_topic} imu:{self.imu_topic} \n"
            f"→ flags: wall={self.topic_flag_wall}, up={self.topic_flag_stairs_up}, down={self.topic_flag_stairs_down} |\n "
            f"wall_th={self.wall_th_m}m, cooldown(wall/stairs)={self.wall_cooldown}/{self.stairs_cooldown}s | \n"
            f"pitch enter/flat={math.degrees(self.pitch_enter):.1f}°/{math.degrees(self.pitch_flat):.1f}°, flat_hold={self.flat_hold_s}s"
        )

    # ---------------- 유틸 ----------------
    def now_sec(self) -> float: # ROS 시계를 초 단위로 반환. 쿨다운 및 평지 유지시간 계산에 사용
        return self.get_clock().now().nanoseconds * 1e-9

    @staticmethod
    def quat_to_fvec(qx, qy, qz, qw):
        """
        로봇 body x축의 월드 성분 f=[fx,fy,fz] (R의 첫 번째 열로 변환)
        - fx = 1 - 2(y^2 + z^2)
        - fy = 2(xy + wz)
        - fz = 2(xz - wy)
        """
        n2 = qx*qx + qy*qy + qz*qz + qw*qw
        if n2 <= 0.0:
            return None
        n = n2 ** 0.5
        if not (0.5 < n < 2.0):
            return None
        x = qx/n; y = qy/n; z = qz/n; w = qw/n
        fx = 1.0 - 2.0*(y*y + z*z)
        fy = 2.0*(x*y + w*z)
        fz = 2.0*(x*z - w*y)
        return fx, fy, fz

    # ---------------- 콜백 ----------------
    def cb_front_distance(self, msg: Float32): # 정면 최소거리를 입력받아 벽 플래그를 트리거하는 이벤트 처리 핵심
        """정면 거리 입력 → 임계 이하면 /flag/wall_near 1회 트리거, 메시지는 Empty()"""
        self.last_front_distance = float(msg.data)
        now = self.now_sec()
        if self.last_front_distance <= self.wall_th_m and (now - self.last_wall_trig_time) >= self.wall_cooldown:
            self.pub_wall.publish(Empty())   # /flag/wall_near 1회 발행
            self.last_wall_trig_time = now
            self.get_logger().info(f"[WALL] front={self.last_front_distance:.2f} m ≤ {self.wall_th_m:.2f} m → {self.topic_flag_wall}")

    def cb_imu(self, msg: Imu):
        """IMU 입력 → 피치 기반 경사 진입/복귀 판단, 평지 안정화 시 계단 플래그 발행"""
        q = msg.orientation
        if (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 0.0):
            return
        if len(msg.orientation_covariance) and msg.orientation_covariance[0] == -1.0:
            return

        f = self.quat_to_fvec(q.x, q.y, q.z, q.w)
        if f is None:
            return
        fx, fy, fz = f
        self.fz_now = fz
        # fz ≈ sin(pitch)로 가정 (롤이 과도하지 않을 때 유효)
        self.pitch_now = math.asin(clamp(fz, -1.0, 1.0))
        self.have_att = True # have_att는 유효한 자세를 받은 적 있는지 여부

        abs_pitch = abs(self.pitch_now)
        now = self.now_sec()

        # (1) 경사 진입 감지
        if not self.saw_incline and abs_pitch >= self.pitch_enter:
            self.saw_incline = True # saw_incline 경사구간을 밟은적 있는지 여부
            self.incline_sign = 1 if self.pitch_now > 0.0 else -1 # +1 오르막, -1 내리막으로 저장
            self.on_flat_since = None # 평지 후보 타이머 리셋
            # self.get_logger().info(f"[STAIRS] incline detected sign={self.incline_sign:+d}, pitch={math.degrees(self.pitch_now):.1f}°")
            return

        # (2) 평지 후보 유지 시간 누적
        if self.saw_incline:
            if abs_pitch <= self.pitch_flat:
                if self.on_flat_since is None:
                    self.on_flat_since = now
                else:
                    flat_dur = now - self.on_flat_since
                    # (3) 평지 안정화 + 쿨다운 후 정렬 플래그 발행
                    if flat_dur >= self.flat_hold_s and (now - self.last_stairs_trig_time) >= self.stairs_cooldown:
                        if self.incline_sign >= 0:
                            self.pub_sup.publish(Empty())
                            self.get_logger().info(f"[STAIRS] flat stabilized ({flat_dur:.2f}s), pitch={math.degrees(self.pitch_now):.1f}° → {self.topic_flag_stairs_up}")
                        else:
                            self.pub_sdown.publish(Empty())
                            self.get_logger().info(f"[STAIRS] flat stabilized ({flat_dur:.2f}s), pitch={math.degrees(self.pitch_now):.1f}° → {self.topic_flag_stairs_down}")
                        self.last_stairs_trig_time = now
                        # 리셋
                        self.saw_incline = False
                        self.incline_sign = 0
                        self.on_flat_since = None
            else:
                # 평지 후보 탈락 → 타이머 리셋
                self.on_flat_since = None


def main(args=None):
    rclpy.init(args=args)
    node = MainRun()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
