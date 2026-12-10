"""
adaptive_mesh.py
================
논문 3장 후반의 '적응 공간 격자' (식 15~24, Eggleton 1971 방식).

문제의식 (식 13)
  굽힘강성이 작은 케이블에서 반-격자점 이산화는 전단력 S_n 이 절점마다 부호를
  바꾸는 '공간 진동' 을 만들 수 있다.  곡률이 급하게 변하는 곳(착저점, 끝단)에서
  특히 심하다.  절점을 그런 곳에 몰아주면 같은 절점 수로 오차를 줄일 수 있다.

방법
  균일 격자의 정적 해에서 곡률 Ω3 를 구하고, 다음 합을 최소화하는 절점 배치를 찾는다.
      Σ_j { c_w [Ω3(s_j) - Ω3(s_{j-1})] + (s_j - s_{j-1}) }²            (15)
  첫 항은 곡률 변화가 큰 곳에 절점을 모으고, 둘째 항은 절점 간격이 너무
  벌어지지 않게 한다.  c_w 가 클수록 곡률 쪽에 비중을 둔다.

  균일하게 변하는 새 변수 q (Δq = 일정) 를 도입하면 변분문제의 해가
      ds/dq = β / (c_w Ω'_s(s) + 1)                                    (22)
  이고, Ω'_s 는 정규화한 곡률 기울기
      Ω'_sk = |Ω3k - Ω3k-1| / max|Ω3k - Ω3k-1|     (0 ~ 1)              (21)
  경계조건 s(q=0)=0, s(q=L)=L 을 만족하는 β 를 사격법(shooting) +
  이분법으로 찾는다.  β 범위는  1 ≤ β ≤ 1 + c_w   (식 23, 24).
  각 시도 β 마다 q=0 → q=L 를 4차 Runge-Kutta 로 적분한다.

구현 메모
  * 재료가 다른 구간(segment) 경계는 반드시 절점이어야 하므로, 구간마다
    따로 식 (22) 를 풀고 구간별 절점 수는 그대로 둔다.  정규화(식 21) 는 전체 케이블 기준.
  * 곡률 Ω3 = ∂φ/∂s 는 요소별로 Δφ/Δs 를 구한 뒤 절점에서 평균한다.
"""

import numpy as np

from materials import Mesh


def nodal_curvature(mesh: Mesh, phi: np.ndarray) -> np.ndarray:
    """절점 곡률 Ω3 (요소 곡률 Δφ/Δs 의 평균)."""
    k_e = np.diff(phi) / np.diff(mesh.s)
    return np.r_[k_e[0], 0.5 * (k_e[:-1] + k_e[1:]), k_e[-1]]


def curvature_gradient(mesh: Mesh, phi: np.ndarray) -> np.ndarray:
    """식 (21): 요소별 정규화 곡률 기울기 Ω'_s (0~1)."""
    om = nodal_curvature(mesh, phi)
    d = np.abs(np.diff(om))
    return d / d.max()


def _rk4_s_of_q(beta, cw, q_nodes, s0, omega_fun, substeps=20):
    """ds/dq = β/(c_w Ω'(s)+1) 를 q_nodes 를 따라 RK4 로 적분 → 각 q 에서의 s."""
    f = lambda s: beta / (cw * omega_fun(s) + 1.0)
    s = s0
    out = [s0]
    for qa, qb in zip(q_nodes[:-1], q_nodes[1:]):
        h = (qb - qa) / substeps
        for _ in range(substeps):
            k1 = f(s)
            k2 = f(s + 0.5 * h * k1)
            k3 = f(s + 0.5 * h * k2)
            k4 = f(s + h * k3)
            s = s + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        out.append(s)
    return np.array(out)


def adapt(mesh: Mesh, phi: np.ndarray, cw: float = 20.0, verbose: bool = False) -> Mesh:
    """정적 해의 경사각 φ 로부터 적응 격자를 만든다 (구간별 절점 수 유지)."""
    om_p = curvature_gradient(mesh, phi)                 # 요소별 Ω'_s
    s_mid = 0.5 * (mesh.s[:-1] + mesh.s[1:])

    def omega_fun(s):                                    # 요소 중점값을 선형보간
        return float(np.interp(s, s_mid, om_p))

    new_s = [0.0]
    for k, (a, b) in enumerate(mesh.segment_bounds()):
        ne = int(np.sum(mesh.seg_of_elem == k))
        Lk = b - a
        q_nodes = a + Lk * np.arange(ne + 1) / ne       # q 는 균일 간격
        lo, hi = 1.0, 1.0 + cw                           # 식 (23), (24)
        for _ in range(60):                              # 이분법
            beta = 0.5 * (lo + hi)
            s_end = _rk4_s_of_q(beta, cw, q_nodes, a, omega_fun)[-1]
            if s_end < b:      # 오차함수 s(q=L) - L
                lo = beta
            else:
                hi = beta
        s_k = _rk4_s_of_q(0.5 * (lo + hi), cw, q_nodes, a, omega_fun)
        s_k[-1] = b                                      # 경계는 정확히 맞춘다
        new_s.extend(list(s_k[1:]))
        if verbose:
            d = np.diff(s_k)
            print(f"  구간 {k}: β={0.5 * (lo + hi):.3f}, 간격 {d.min():.3f} ~ {d.max():.3f} m")
    return mesh.with_nodes(np.array(new_s))


def remap(mesh_old: Mesh, Y_old: np.ndarray, mesh_new: Mesh) -> np.ndarray:
    """옛 격자의 해를 새 격자로 선형 보간 (새 정적해의 초기 추정값)."""
    return np.stack([np.interp(mesh_new.s, mesh_old.s, Y_old[:, m])
                     for m in range(Y_old.shape[1])], axis=1)
