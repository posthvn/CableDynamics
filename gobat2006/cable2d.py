"""
cable2d.py
==========
논문 2장의 2차원 케이블 지배방정식 (식 1~10) 과 경계조건 (5장, 식 33~36).

[절점 변수]  — 논문 Y = [ε, S_n, u, v, φ, Ω3]^T  (식 7)
  코드에서는 아래 8개를 쓴다.

     Y = [ T,  S_n,  u,  v,  φ,  M_b,  x,  z ]
          0    1    2   3   4    5    6   7

  T   : 유효장력 T(ε) = EA·ε         (논문은 변형률 ε 를 미지수로 사용)
  S_n : 전단력
  u   : 접선방향 속도,  v : 법선방향 속도
  φ   : 연직선으로부터 잰 케이블 경사각 (φ=0 연직, φ=90° 수평)
  M_b : 굽힘모멘트 EI·Ω3             (논문은 곡률 Ω3 를 미지수로 사용)
  x, z: 절점 위치 (x 수평, z 연직 위쪽 +)  ← 논문 6.1절 식 (42) 의 좌표

  ★ 왜 ε, Ω3 대신 T, M_b 인가?
    한 구간(같은 재료) 안에서는 ∂T/∂s = T'(ε)∂ε/∂s, ∂M_b/∂s = EI ∂Ω3/∂s 로
    논문 식과 완전히 같다.  그러나 체인+AxPack, 예인케이블+로프처럼 EA·EI 가
    다른 재료가 이어진 절점에서는 "장력·모멘트" 가 연속이고 ε, Ω3 는 불연속이다.
    절점에 값 하나만 두는 유한차분에서는 연속인 양을 미지수로 잡아야 이음부가
    올바르게 처리된다.  ε = T/EA, Ω3 = M_b/EI 는 요소마다 그 요소의 EA, EI 로 계산.

  ★ 왜 위치 x, z 를 미지수에 넣었나?
    논문은 위치를 매 반복마다 식 (42) 로 따로 적분한다(6.1절).  여기서는 식 (42)
    자체를 두 개의 방정식으로 추가해서 뉴턴 반복에 함께 넣었다.  해는 같고,
    해저면 접촉처럼 위치에 의존하는 힘을 더 안정적으로 다룰 수 있다.
    (논문 방식 = 해저면 힘을 '지연(lag)' 시키는 방식도 solver 옵션으로 재현 가능.)

[방향 벡터]  (x, z) 성분
  접선 t = ( sinφ,  cosφ)   — s 가 증가하는 방향 (앵커 → 부이)
  법선 n = ( cosφ, -sinφ)   — n = ∂t/∂φ
  케이블 속도 = u·t + v·n  →  수평속도 = u sinφ + v cosφ,  연직속도 = u cosφ - v sinφ (식 34)

[지배방정식]  M(Y)·∂Y/∂t + K(Y)·∂Y/∂s + F(Y) = 0   (식 7)
  (1) 접선 운동량:  ∂T/∂s - S_n ∂φ/∂s - m ∂u/∂t + m v ∂φ/∂t - w cosφ - D_t = 0
  (2) 법선 운동량:  ∂S_n/∂s + T ∂φ/∂s - (m+m_a)∂v/∂t
                     - [m u + (¼ρπd² + m_a)(U cosφ + V sinφ)] ∂φ/∂t + w sinφ - D_n = 0
  (3) 접선 적합조건: ∂u/∂s - v ∂φ/∂s - ∂ε/∂t = 0
  (4) 법선 적합조건: ∂v/∂s + u ∂φ/∂s - (1+ε) ∂φ/∂t = 0
  (5) 곡률 정의:    ∂φ/∂s - Ω3 = 0
  (6) 모멘트 평형:  EI ∂Ω3/∂s + S_n (1+ε)^3 = 0
  (42) 위치:        ∂x/∂s - (1+ε) sinφ = 0,   ∂z/∂s - (1+ε) cosφ = 0

  항력 (Morison):  D_t = ½ρ π d C_dt u_r|u_r|√(1+ε),   D_n = ½ρ d C_dn v_r|v_r|√(1+ε)
  u_r, v_r 는 해류에 대한 상대속도.  U, V 는 해류의 연직·수평 성분.

  ※ 논문 식 (2) 의 "¼ρ_w π d" 는 단위가 맞지 않는 오타로 ¼ρ_w π d² (배제질량) 이 맞다.
  ※ 논문 식 (9) K 행렬 1행의 "S_n" 은 식 (1) 과 맞추려면 "-S_n" 이어야 한다.
"""

from dataclasses import dataclass

import numpy as np

from materials import RHO_W, Mesh

# 절점 변수 번호 (가독성을 위해 이름으로 쓴다)
T_, SN, U, V, PHI, MB, X, Z = range(8)
NAMES = ["T", "S_n", "u", "v", "phi", "M_b", "x", "z"]


@dataclass
class Bottom:
    """해저면 = 선형 탄성 기초 (5.3절, 식 35~36).

    z_bot : 해저면 높이 [m]
    k     : 단위길이 당 강성 [N/m^2]   F_bot  = k (z_bot - z)   (침투했을 때만)
    b     : 단위길이 당 감쇠 [N s/m^2]  F_damp = -b · (연직속도)   (동적 해석만)
    static_cap : True 이면 정적 해석에서 F_bot ≤ w_o (수중중량) 로 제한 (논문 5.3절).
                 논문처럼 해저면 힘을 '지연' 시키는 반복(그림 2)에서는 이 제한이
                 반복을 안정시킨다.  위치까지 함께 푸는 뉴턴 반복(이 코드 기본값)에서는
                 제한이 없는 편이 수렴이 빠르다 (제한 구간에서 강성이 0 이 되므로).
    """

    z_bot: float = 0.0
    k: float = 3.0e4
    b: float = 300.0
    static_cap: bool = False


def _zero_current(x, z, t):
    return 0.0 * x, 0.0 * x


class Cable2D:
    """2차원 케이블 모델: M, K, F 행렬과 경계조건을 제공한다.

    current(x, z, t) -> (U_h 수평유속, U_v 연직유속)  [m/s]
    """

    N = 8
    names = NAMES

    def __init__(self, current=None, bottom: Bottom | None = None,
                 rho: float = RHO_W, T_ref: float = 1000.0, V_ref: float = 1.0):
        self.current = current or _zero_current
        self.bottom = bottom
        self.rho = rho
        self.T_ref = T_ref          # 수렴판정용 장력 척도 [N]  (식 39 의 χ)
        self.V_ref = V_ref          # 수렴판정용 속도 척도 [m/s]

    # ==================================================================
    # 해류 성분과 항력
    # ==================================================================
    def _current_tn(self, Y, t):
        """해류의 접선/법선 성분 (U_t, U_n)."""
        c, s = np.cos(Y[:, PHI]), np.sin(Y[:, PHI])
        Uh, Uv = self.current(Y[:, X], Y[:, Z], t)
        Ut = Uh * s + Uv * c          # t·(U_h, U_v)
        Un = Uh * c - Uv * s          # n·(U_h, U_v)
        return Ut, Un

    def bottom_force(self, Y, P, static: bool):
        """해저면이 절점을 밀어 올리는 힘 [N/m] (연직 위 방향, 식 35~36)."""
        if self.bottom is None:
            return np.zeros(len(Y))
        bt = self.bottom
        pen = bt.z_bot - Y[:, Z]                       # 침투 깊이 (>0 이면 접촉)
        f = bt.k * np.maximum(pen, 0.0)                # 식 (35)
        if static:
            if bt.static_cap:
                f = np.minimum(f, np.maximum(P["w"], 0.0))  # 정적: F_bot ≤ w_o
            return f
        vz = Y[:, U] * np.cos(Y[:, PHI]) - Y[:, V] * np.sin(Y[:, PHI])  # 연직속도
        f = f - bt.b * vz * (pen > 0.0)                # 식 (36) 감쇠
        return np.maximum(f, 0.0)                      # 해저면은 밀기만 한다

    # ==================================================================
    # 식 (8) M 행렬 : ∂Y/∂t 의 계수
    # ==================================================================
    def M(self, Yb, P, t):
        ns = len(Yb)
        M = np.zeros((ns, 8, 8))
        m, ma, EA = P["m"], P["ma"], P["EA"]
        T, u, v = Yb[:, T_], Yb[:, U], Yb[:, V]
        eps = T / EA
        Ut, _ = self._current_tn(Yb, t)
        M[:, 0, U] = -m                                   # (1) -m ∂u/∂t
        M[:, 0, PHI] = m * v                              # (1) +m v ∂φ/∂t
        M[:, 1, V] = -(m + ma)                            # (2) -(m+m_a) ∂v/∂t
        M[:, 1, PHI] = -(m * u + (P["rhoA"] + ma) * Ut)   # (2) -[mu + (ρA+m_a)U_t] ∂φ/∂t
        M[:, 2, T_] = -1.0 / EA                           # (3) -∂ε/∂t = -(1/EA)∂T/∂t
        M[:, 3, PHI] = -(1.0 + eps)                       # (4) -(1+ε) ∂φ/∂t
        return M

    # ==================================================================
    # 식 (9) K 행렬 : ∂Y/∂s 의 계수
    # ==================================================================
    def K(self, Yb, P):
        ns = len(Yb)
        K = np.zeros((ns, 8, 8))
        K[:, 0, T_] = 1.0                 # (1) ∂T/∂s   (= T'(ε) ∂ε/∂s)
        K[:, 0, PHI] = -Yb[:, SN]         # (1) -S_n ∂φ/∂s
        K[:, 1, SN] = 1.0                 # (2) ∂S_n/∂s
        K[:, 1, PHI] = Yb[:, T_]          # (2) +T ∂φ/∂s
        K[:, 2, U] = 1.0                  # (3) ∂u/∂s
        K[:, 2, PHI] = -Yb[:, V]          # (3) -v ∂φ/∂s
        K[:, 3, V] = 1.0                  # (4) ∂v/∂s
        K[:, 3, PHI] = Yb[:, U]           # (4) +u ∂φ/∂s
        K[:, 4, PHI] = 1.0                # (5) ∂φ/∂s
        K[:, 5, MB] = 1.0                 # (6) ∂M_b/∂s  (= EI ∂Ω3/∂s)
        K[:, 6, X] = 1.0                  # (42) ∂x/∂s
        K[:, 7, Z] = 1.0                  # (42) ∂z/∂s
        return K

    # ==================================================================
    # 식 (10) F 벡터 : 나머지 항 (중량, 항력, 해저면, ...)
    # ==================================================================
    def F(self, Y, P, t, static: bool, Y_bottom=None):
        """Y_bottom 이 주어지면 해저면 힘을 그 (고정된) 위치로 계산한다
        → 논문처럼 해저면 힘을 뉴턴 자코비안에서 빼는 '지연' 방식 (그림 2 재현용)."""
        T, Sn, u, v, phi = Y[:, T_], Y[:, SN], Y[:, U], Y[:, V], Y[:, PHI]
        eps = T / P["EA"]
        c, s = np.cos(phi), np.sin(phi)
        Ut, Un = self._current_tn(Y, t)
        ur, vr = u - Ut, v - Un                        # 해류에 대한 상대속도
        sq = np.sqrt(np.maximum(1.0 + eps, 1e-6))      # √(1+ε)
        Dt = 0.5 * self.rho * P["cdt_pd"] * ur * np.abs(ur) * sq    # 접선 항력
        Dn = 0.5 * self.rho * P["cdn_d"] * vr * np.abs(vr) * sq     # 법선 항력
        Yfb = Y if Y_bottom is None else Y_bottom
        w = P["w"] - self.bottom_force(Yfb, P, static)  # 해저면 반력 = 수중중량 감소
        Fv = np.zeros_like(Y)
        Fv[:, 0] = -w * c - Dt                         # (1)
        Fv[:, 1] = w * s - Dn                          # (2)
        Fv[:, 4] = -Y[:, MB] / P["EI"]                 # (5) -Ω3
        Fv[:, 5] = Sn * (1.0 + eps) ** 3               # (6) S_n (1+ε)^3
        Fv[:, 6] = -(1.0 + eps) * s                    # (42)
        Fv[:, 7] = -(1.0 + eps) * c                    # (42)
        return Fv

    # ==================================================================
    # 수렴 판정용 척도 χ (식 39) 와 수치미분 간격
    # ==================================================================
    def error_scale(self, Y, mesh: Mesh):
        sc = np.ones_like(Y)
        sc[:, T_] = self.T_ref
        sc[:, SN] = self.T_ref
        sc[:, U] = self.V_ref
        sc[:, V] = self.V_ref
        sc[:, PHI] = 1.0                       # [rad]
        sc[:, MB] = mesh.node_max("EI") * 1.0  # EI × (곡률 1 rad/m)
        sc[:, X] = 1.0                         # [m]
        sc[:, Z] = 1.0
        return sc

    # ==================================================================
    # 경계조건 (5장).  각 함수는 "잔차 = 0" 이 되어야 하는 값들을 돌려준다.
    # ==================================================================
    @staticmethod
    def bc_anchor(x0=0.0, z0=0.0):
        """앵커(s=0): 모멘트 0, 속도 0, 위치 고정  → 5개 (식 33, 34 + 위치)."""
        def f(Y0, t):
            return np.array([Y0[MB], Y0[U], Y0[V], Y0[X] - x0, Y0[Z] - z0])
        return f

    @staticmethod
    def bc_top_position(x_top, z_top):
        """정적 해석에서 상단 위치를 지정 (해양플랫폼/부이 위치를 아는 경우) → 3개."""
        def f(Yn, t):
            return np.array([Yn[MB], Yn[X] - x_top, Yn[Z] - z_top])
        return f

    @staticmethod
    def bc_top_force(Fx, Fz):
        """식 (33): 상단 외력 지정 (Fx 수평, Fz 연직) → 3개.
        케이블이 상단에 작용하는 힘 = T t + S_n n."""
        def f(Yn, t):
            T, Sn, phi = Yn[T_], Yn[SN], Yn[PHI]
            return np.array([Yn[MB],
                             Fx - (T * np.sin(phi) + Sn * np.cos(phi)),
                             Fz - (T * np.cos(phi) - Sn * np.sin(phi))])
        return f

    @staticmethod
    def bc_top_velocity(vel_fun):
        """식 (34): 동적 해석에서 상단 속도 지정 → 3개.
        vel_fun(t) -> (수평속도 V_n, 연직속도 U_n)."""
        def f(Yn, t):
            Vh, Uv = vel_fun(t)
            u, v, phi = Yn[U], Yn[V], Yn[PHI]
            return np.array([Yn[MB],
                             Uv - (u * np.cos(phi) - v * np.sin(phi)),
                             Vh - (u * np.sin(phi) + v * np.cos(phi))])
        return f


    @staticmethod
    def bc_top_motion(pos_fun):
        """(논문에 없는 선택지) 동적 해석에서 상단 '위치' 를 직접 지정 → 3개.
        pos_fun(t) -> (x_top, z_top).

        이 코드는 위치 x, z 를 미지수로 가지므로 위치 경계조건을 줄 수 있다.
        속도 경계조건(식 34) 은 형상을 공간적분한 상단 위치가 시간적분한 상단
        속도와 이산화 오차만큼 어긋날 수 있다 (착저부처럼 곡률이 급한 곳에서
        Δs² 크기로 조금씩 누적).  운동이 '위치' 로 주어지는 문제에서는 이 조건이
        그런 누적(drift) 을 원천적으로 없앤다.  연속체 극한에서는 식 (34) 와 같다.
        """
        def f(Yn, t):
            xt, zt = pos_fun(t)
            return np.array([Yn[MB], Yn[X] - xt, Yn[Z] - zt])
        return f


# ----------------------------------------------------------------------
# 출력용 도우미
# ----------------------------------------------------------------------
def total_tension(Y):
    """절점의 '전체 장력' = |T t + S_n n| = √(T² + S_n²)."""
    return np.hypot(Y[..., T_], Y[..., SN])


def catenary_guess(mesh: Mesh, x_top: float, z_top: float, w_avg: float | None = None,
                   bottom: Bottom | None = None):
    """정적 해석의 초기 추정값: 해저면에 놓인 부분 + 현수선(catenary).

    앵커 (0,0), 상단 (x_top, z_top), 케이블 길이 L 이 주어졌을 때
    a = H/w (H: 수평장력) 를 이분법으로 찾는다.
        현수부 길이  S  = √(Z² + 2aZ)
        현수부 수평폭 Xs = a·acosh(1 + Z/a)
        조건: (L - S) + Xs = x_top   (해저면 길이 + 현수부 수평폭)
    해류·신축·굽힘은 무시한 근사이므로 뉴턴 반복의 출발점으로만 쓴다.
    bottom 을 주면 해저면에 놓인 부분을 평형 침투깊이 w/k 만큼 내려 둔다
    (자코비안이 처음부터 해저면 강성을 '보도록' 하기 위함).
    """
    L = mesh.length
    P = mesh.props
    if w_avg is None:
        ds = np.diff(mesh.s)
        w_avg = max(np.sum(P["w"] * ds) / L, 1e-3)
    Zt = z_top

    def mismatch(a):
        S = np.sqrt(Zt ** 2 + 2 * a * Zt)
        Xs = a * np.arccosh(1 + Zt / a)
        return (L - S) + Xs - x_top

    lo, hi = 1e-3, 1e6
    if mismatch(lo) * mismatch(hi) > 0:
        raise ValueError("현수선 초기값을 만들 수 없음 (케이블이 너무 짧거나 김)")
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if mismatch(lo) * mismatch(mid) <= 0:
            hi = mid
        else:
            lo = mid
    a = np.sqrt(lo * hi)
    H = a * w_avg
    S = np.sqrt(Zt ** 2 + 2 * a * Zt)
    s_td = L - S                                  # 착저점(touchdown) 의 s

    n = mesh.n_nodes
    Y = np.zeros((n, 8))
    s = mesh.s
    sig = np.maximum(s - s_td, 0.0)               # 착저점부터 잰 현수부 길이
    Y[:, PHI] = 0.5 * np.pi - np.arctan(sig / a)  # 경사각
    Y[:, T_] = H * np.sqrt(1 + (sig / a) ** 2)
    Y[:, X] = np.where(s < s_td, s, s_td + a * np.arcsinh(sig / a))
    Y[:, Z] = np.where(s < s_td, 0.0, a * (np.sqrt(1 + (sig / a) ** 2) - 1))
    curv = np.where(s < s_td, 0.0, -a / (a ** 2 + sig ** 2))
    Y[:, MB] = mesh.node_max("EI") * curv
    if bottom is not None:
        on_bottom = s < s_td
        Y[on_bottom, Z] = bottom.z_bot - mesh.node_max("w")[on_bottom] / bottom.k
    return Y
