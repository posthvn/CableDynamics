"""
cable3d.py
==========
3차원 예인 케이블 모델 (논문 7.1절 '예인 수평 배열' 재현용).

논문은 2차원 식만 싣고 3차원 식은 Tjavaras(1996) 를 인용만 한다.  여기서는
cable2d.py 와 "똑같은 구조" (M·∂Y/∂t + K·∂Y/∂s + F = 0, 같은 솔버) 로
3차원 식을 직접 유도해서 쓴다.  굽힘·비틀림 강성은 무시한다.
  - 예인 케이블 장력 3만~9.5만 N 에 EI = 1000 N·m² 이면 굽힘 경계층 길이
    √(EI/T) ≈ 0.1~0.2 m 로 절점 간격(1 m) 보다 훨씬 짧아 전체 응답에 영향이 없다.
  - 논문이 비교한 Ablow & Schechter(1983) 의 TCABLE 도 굽힘을 넣지 않았다.

[절점 변수]  N = 9
     Y = [ T,  u,  v,  w,  φ,  θ,  x,  y,  z ]
          0    1   2   3   4   5   6   7   8
  T       : 유효장력 (ε = T/EA)
  u, v, w : 케이블 속도의 접선(t)·법선(n)·종법선(b) 성분
  φ, θ    : 접선 방향을 나타내는 두 오일러 각
            t = (sinφ cosθ, sinφ sinθ, cosφ)   φ: 연직(z, 위쪽)으로부터, θ: 수평 방위각
  x, y, z : 위치 (z 는 위쪽이 +, 해면 z=0 → 수심 = -z)

[국소 좌표계]  (2D 의 t, n 을 그대로 3D 로 확장)
  t = ( sφcθ,  sφsθ,  cφ)
  n = ∂t/∂φ = ( cφcθ,  cφsθ, -sφ)
  b = t × n = (  -sθ,     cθ,   0)
  미분:  dt = n dφ + sφ b dθ,  dn = -t dφ + cφ b dθ,  db = -(sφ t + cφ n) dθ

[지배방정식]
  운동량  m·a = ∂(T t)/∂s + (중량) + (항력) + (유체 관성력)
   (t)  ∂T/∂s           - m(u̇ - vφ̇ - w sφ θ̇)                      - w_o cφ - D_t = 0
   (n)  T ∂φ/∂s         - m(v̇ + uφ̇ - w cφ θ̇) - m_a v̇ + (ρA+m_a)U̇_n + w_o sφ - D_n = 0
   (b)  T sφ ∂θ/∂s      - m(ẇ + u sφ θ̇ + v cφ θ̇) - m_a ẇ + (ρA+m_a)U̇_b      - D_b = 0
       (U̇_n = -U_t φ̇ + U_b cφ θ̇,  U̇_b = -U_t sφ θ̇ - U_n cφ θ̇ : 회전하는 좌표계에서 본
        해류 성분의 시간변화.  θ̇ = 0, w = 0 이면 정확히 논문 식 (1), (2) 가 된다.)
  적합조건  ∂/∂t[(1+ε)t] = ∂/∂s[u t + v n + w b]
   (t)  ∂u/∂s - v ∂φ/∂s - w sφ ∂θ/∂s - ∂ε/∂t = 0
   (n)  ∂v/∂s + u ∂φ/∂s - w cφ ∂θ/∂s - (1+ε) ∂φ/∂t = 0
   (b)  ∂w/∂s + (u sφ + v cφ) ∂θ/∂s - (1+ε) sφ ∂θ/∂t = 0
  위치  ∂(x,y,z)/∂s = (1+ε) t
  항력 (cross-flow 원리): V_N = √(v_r²+w_r²)
        D_t = ½ρ(πd C_dt) u_r|u_r|√(1+ε),  D_n = ½ρ(d C_dn) v_r V_N √(1+ε),  D_b = ½ρ(d C_dn) w_r V_N √(1+ε)

[경계조건]
  예인선(s=L) 6개 : 속도 3성분 = 예인선 속도, 위치 3성분 = 예인선 위치
  꼬리(s=0) 3개   : T = 0 (자유단),  v_r = 0, w_r = 0
     굽힘이 없으면 자유단에서 T=0 이 되어 법선 방정식 T∂φ/∂s = (…) 이 특이해진다.
     해가 매끈하려면 끝점에서 (…) = 0, 즉 끝 요소의 법선력 평형이 필요하다.
     끝점의 질량·중량을 무시하면 이것은 "꼬리 끝이 상대유속 방향으로 정렬된다"
     (법선 상대속도 = 0) 는 조건이 된다.  (논문은 굽힘을 넣어 T=S_n=Ω=0 을 쓴다.)
"""

import numpy as np

from materials import RHO_W, Mesh

T_, U, V, W, PHI, TH, PX, PY, PZ = range(9)   # PX,PY,PZ = 위치 x,y,z 의 번호
NAMES = ["T", "u", "v", "w", "phi", "theta", "x", "y", "z"]


def frame(phi, th):
    """국소 좌표계 (t, n, b) — 각각 (..., 3) 배열."""
    sp, cp, st, ct = np.sin(phi), np.cos(phi), np.sin(th), np.cos(th)
    t = np.stack([sp * ct, sp * st, cp], axis=-1)
    n = np.stack([cp * ct, cp * st, -sp], axis=-1)
    b = np.stack([-st, ct, 0.0 * sp], axis=-1)
    return t, n, b


def _zero_current(x, y, z, t):
    return 0.0 * x, 0.0 * x, 0.0 * x


class Cable3D:
    """3차원 케이블 모델 (굽힘 없음).

    current(x, y, z, t) -> (Ux, Uy, Uz)  해류 속도 [m/s]
    """

    N = 9
    names = NAMES

    def __init__(self, current=None, rho: float = RHO_W,
                 T_ref: float = 1.0e4, V_ref: float = 1.0):
        self.current = current or _zero_current
        self.rho = rho
        self.T_ref = T_ref
        self.V_ref = V_ref

    # ------------------------------------------------------------------
    def _current_tnb(self, Y, t):
        tv, nv, bv = frame(Y[:, PHI], Y[:, TH])
        Uc = np.stack(self.current(Y[:, PX], Y[:, PY], Y[:, PZ], t), axis=-1)
        return (np.sum(Uc * tv, axis=1), np.sum(Uc * nv, axis=1), np.sum(Uc * bv, axis=1))

    # ------------------------------------------------------------------
    # M : ∂Y/∂t 의 계수
    # ------------------------------------------------------------------
    def M(self, Yb, P, t):
        ns = len(Yb)
        M = np.zeros((ns, 9, 9))
        m, ma, EA, rA = P["m"], P["ma"], P["EA"], P["rhoA"]
        T, u, v, w, phi = Yb[:, T_], Yb[:, U], Yb[:, V], Yb[:, W], Yb[:, PHI]
        sp, cp = np.sin(phi), np.cos(phi)
        eps = T / EA
        Ut, Un, Ub = self._current_tnb(Yb, t)
        # (t) 운동량
        M[:, 0, U] = -m
        M[:, 0, PHI] = m * v
        M[:, 0, TH] = m * w * sp
        # (n) 운동량
        M[:, 1, V] = -(m + ma)
        M[:, 1, PHI] = -(m * u + (rA + ma) * Ut)
        M[:, 1, TH] = m * w * cp + (rA + ma) * Ub * cp
        # (b) 운동량
        M[:, 2, W] = -(m + ma)
        M[:, 2, TH] = -m * (u * sp + v * cp) - (rA + ma) * (Ut * sp + Un * cp)
        # 적합조건
        M[:, 3, T_] = -1.0 / EA
        M[:, 4, PHI] = -(1.0 + eps)
        M[:, 5, TH] = -(1.0 + eps) * sp
        return M

    # ------------------------------------------------------------------
    # K : ∂Y/∂s 의 계수
    # ------------------------------------------------------------------
    def K(self, Yb, P):
        ns = len(Yb)
        K = np.zeros((ns, 9, 9))
        T, u, v, w, phi = Yb[:, T_], Yb[:, U], Yb[:, V], Yb[:, W], Yb[:, PHI]
        sp, cp = np.sin(phi), np.cos(phi)
        K[:, 0, T_] = 1.0                       # ∂T/∂s
        K[:, 1, PHI] = T                        # T ∂φ/∂s
        K[:, 2, TH] = T * sp                    # T sφ ∂θ/∂s
        K[:, 3, U] = 1.0                        # ∂u/∂s
        K[:, 3, PHI] = -v                       # - v ∂φ/∂s
        K[:, 3, TH] = -w * sp                   # - w sφ ∂θ/∂s
        K[:, 4, V] = 1.0                        # ∂v/∂s
        K[:, 4, PHI] = u                        # + u ∂φ/∂s
        K[:, 4, TH] = -w * cp                   # - w cφ ∂θ/∂s
        K[:, 5, W] = 1.0                        # ∂w/∂s
        K[:, 5, TH] = u * sp + v * cp           # + (u sφ + v cφ) ∂θ/∂s
        K[:, 6, PX] = 1.0                       # ∂x/∂s
        K[:, 7, PY] = 1.0                       # ∂y/∂s
        K[:, 8, PZ] = 1.0                       # ∂z/∂s
        return K

    # ------------------------------------------------------------------
    # F : 중량, 항력, 위치식의 우변
    # ------------------------------------------------------------------
    def F(self, Y, P, t, static: bool, Y_bottom=None):
        T, u, v, w, phi = Y[:, T_], Y[:, U], Y[:, V], Y[:, W], Y[:, PHI]
        eps = T / P["EA"]
        sp, cp = np.sin(phi), np.cos(phi)
        Ut, Un, Ub = self._current_tnb(Y, t)
        ur, vr, wr = u - Ut, v - Un, w - Ub
        VN = np.sqrt(vr ** 2 + wr ** 2)                    # 법선면 상대속도 크기
        sq = np.sqrt(np.maximum(1.0 + eps, 1e-6))
        Dt = 0.5 * self.rho * P["cdt_pd"] * ur * np.abs(ur) * sq
        Dn = 0.5 * self.rho * P["cdn_d"] * vr * VN * sq
        Db = 0.5 * self.rho * P["cdn_d"] * wr * VN * sq
        wo = P["w"]
        tv, _, _ = frame(phi, Y[:, TH])
        Fv = np.zeros_like(Y)
        Fv[:, 0] = -wo * cp - Dt
        Fv[:, 1] = wo * sp - Dn
        Fv[:, 2] = -Db
        Fv[:, 6:9] = -(1.0 + eps)[:, None] * tv
        return Fv

    # ------------------------------------------------------------------
    def error_scale(self, Y, mesh: Mesh):
        sc = np.ones_like(Y)
        sc[:, T_] = self.T_ref
        sc[:, U:W + 1] = self.V_ref
        return sc        # 각도 1 rad, 위치 1 m

    # ------------------------------------------------------------------
    # 경계조건
    # ------------------------------------------------------------------
    def bc_free_end(self):
        """꼬리(s=0): T = 0, 법선·종법선 상대속도 = 0  (3개)."""
        def f(Y0, t):
            Ut, Un, Ub = self._current_tnb(Y0[None, :], t)
            return np.array([Y0[T_] / self.T_ref, Y0[V] - Un[0], Y0[W] - Ub[0]])
        return f

    @staticmethod
    def bc_ship(pos_fun, vel_fun):
        """예인점(s=L): 속도 3 + 위치 3 (6개).
        pos_fun(t), vel_fun(t) -> 길이 3 배열 (전역 좌표)."""
        def f(Yn, t):
            tv, nv, bv = frame(Yn[PHI], Yn[TH])
            Vs = np.asarray(vel_fun(t), float)
            Ps = np.asarray(pos_fun(t), float)
            return np.array([Yn[U] - Vs @ tv, Yn[V] - Vs @ nv, Yn[W] - Vs @ bv,
                             Yn[PX] - Ps[0], Yn[PY] - Ps[1], Yn[PZ] - Ps[2]])
        return f


def straight_tow_guess(mesh: Mesh, speed: float, dip_deg: float = 1.0, rho: float = RHO_W):
    """정상 직진 예인의 초기 추정값: 예인점(원점) 뒤로 곧게 뻗은 케이블.

    장력은 꼬리에서부터 접선 항력을 누적한 값으로 추정한다.
    """
    n = mesh.n_nodes
    P = mesh.props
    ds = np.diff(mesh.s)
    Y = np.zeros((n, 9))
    dT = 0.5 * rho * P["cdt_pd"] * speed ** 2 * ds      # 요소별 접선 항력
    Y[1:, T_] = np.cumsum(dT)
    Y[:, PHI] = np.radians(90.0 - dip_deg)            # 수평에서 dip 만큼 아래로 기울어 꼬리 쪽이 깊다
    L = mesh.length
    Y[:, PX] = (mesh.s - L) * np.sin(Y[:, PHI])
    Y[:, PZ] = (mesh.s - L) * np.cos(Y[:, PHI])
    return Y


def depth(Y):
    """수심 [m] (아래로 +)."""
    return -Y[..., PZ]
