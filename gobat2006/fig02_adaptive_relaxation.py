"""
그림 2 재현 시도: 적응 이완(adaptive relaxation, 논문 6장 식 38~41).

    python fig02_adaptive_relaxation.py          # 약 1분

[논문 내용]
  비선형 반복  Y^{k+1} = Y^k + μ ΔY^k                                 (38)
  오차         σ^k = (1/Nn) Σ_m (1/χ_m) Σ_j |ΔY^k_{j,m}|              (39)
  σ 가 커지면  μ ← μ / R1   (R1 = 1.1)                               (40)
  σ 가 줄면    μ ← μ · R2   (R2 = 1.02),  μ0/1000 ≤ μ ≤ μ0           (41)

  그림 2: '해저면과 닿는 계류선' 의 정적 해.  상수 μ = 0.004 (수렴하는 최댓값)
  는 약 2600 번, μ0 = 0.2 에서 시작한 적응 이완은 약 1100 번 만에 σ = 0.001.

[이 스크립트에서 하는 것]
  논문은 그림 2 에 쓴 계류선이 무엇인지 밝히지 않았다.  여기서는 7.3절의
  얕은 수심 체인 계류(그림 8 과 같은 문제)의 정적 해를 세 가지로 푼다.

  (1) 논문 방식 + 상수 μ  : 해저면 힘을 '지난 반복의 위치' 로 계산하고 자코비안에는
                            넣지 않는다 (논문처럼 위치를 식 42 로 따로 적분하는 것과
                            같은 효과, solver 의 lag_bottom=True).  수렴하는 가장 큰
                            상수 μ 를 찾아서 쓴다.
  (2) 논문 방식 + 적응 이완 (μ0 = 0.2, 논문과 같은 시작값)
  (3) 이 코드 기본 방식      : 위치를 미지수로 넣어 해저면 강성까지 자코비안에 포함
                            (lag_bottom=False) + 적응 이완 μ0 = 1.

  해저면은 부드러운 탄성기초 k = 300 N/m² 로 두고 정적 상한(F_bot ≤ w)을 끈다.
  상한을 켜면 착저 부분의 힘이 일정(=w)해져서 '지연' 의 영향이 거의 없어지고
  상수 μ ≈ 0.1 로도 수렴한다.  논문이 말하는 "해저면 문제는 마지막에 10^-3 정도의
  이완계수가 필요" 한 상황을 만들기 위해 착저 체인 전체가 스프링처럼 반응하도록 했다.

[결과 요약 — README 참고]
  (1) 이 문제에서 수렴하는 가장 큰 상수 μ 는 0.005 (논문 0.004 와 비슷), 약 760 회.
  (2) μ0 = 0.2 적응 이완은 '수렴' 하지만, 체인(80.8 m)이 앵커와 부이를 잇는 직선
      (62.7 m) 위에 톱니(zig-zag) 모양으로 접혀 압축력(약 -7000 N)을 받는 비물리적 평형
      (가짜 해)으로 간다.  즉 논문의 적응 이완 이득은 이 재구성 문제에서는 재현되지
      않았다 (논문도 "적당한 시작값이 여전히 필요하다" 고 적고 있다).
  (3) 해저면 강성을 자코비안에 넣으면 이완 없이(μ = 1) 3~6 회에 수렴한다.
      → 이 코드가 위치를 미지수로 넣은 이유.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cable2d as c2
from materials import AXPACK, TRAWLER_CHAIN, Segment, build_mesh
from solver import BoxCableSolver

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

X_TOP, Z_TOP = 46.5, 42.0          # 상단 절점 위치 (그림 8 에서 읽음)
U_CURRENT = 0.5                    # 균일 해류 [m/s]
K_SOFT = 300.0                     # 부드러운 해저면 강성 [N/m^2]
TOL = 1e-3                         # 논문 그림 2 의 수렴 기준 σ = 0.001


def make_mesh(ds=0.5):
    """부록 A.3: 앵커부터 체인 45 m - AxPack - 3.5 m - AxPack - 7 m - AxPack - 23 m."""
    return build_mesh([Segment(TRAWLER_CHAIN, 45.0, ds), Segment(AXPACK, 0.76, ds),
                       Segment(TRAWLER_CHAIN, 3.5, ds), Segment(AXPACK, 0.76, ds),
                       Segment(TRAWLER_CHAIN, 7.0, ds), Segment(AXPACK, 0.76, ds),
                       Segment(TRAWLER_CHAIN, 23.0, ds)])


def main():
    os.makedirs(OUT, exist_ok=True)
    mesh = make_mesh()
    bottom = c2.Bottom(z_bot=0.0, k=K_SOFT, b=0.0, static_cap=False)
    model = c2.Cable2D(current=lambda x, z, t: (U_CURRENT + 0 * x, 0 * x), bottom=bottom)
    sol = BoxCableSolver(model, mesh, diverge_sigma=1e8)
    bcL, bcR = model.bc_anchor(), model.bc_top_position(X_TOP, Z_TOP)
    Y_guess = c2.catenary_guess(mesh, X_TOP, Z_TOP, bottom=bottom)

    def run(mu0, lag, adaptive, max_iter=3000):
        return sol.solve_static(Y_guess, bcL, bcR, mu0=mu0, tol=TOL, max_iter=max_iter,
                                lag_bottom=lag, adaptive=adaptive)

    # 기준 해: 이 코드 기본 방식으로 아주 정확히
    Y_ref, info_ref = sol.solve_static(Y_guess, bcL, bcR, tol=1e-10, max_iter=50)
    assert info_ref.converged

    def is_physical(Y, info):
        """수렴했고 기준 해와 같은 형상인가 (가짜 평형 걸러내기)."""
        return info.converged and np.abs(Y[:, c2.Z] - Y_ref[:, c2.Z]).max() < 0.05

    # ---------------- (1) 논문 방식: 수렴하는 가장 큰 상수 μ 찾기 ----------------
    print("[1] 논문 방식(해저면 힘 지연) + 상수 μ : 수렴하는 가장 큰 값 찾기")
    best = None
    for mu in [0.05, 0.02, 0.01, 0.007, 0.005, 0.004, 0.003]:
        Y, info = run(mu, lag=True, adaptive=False)
        ok = is_physical(Y, info)
        print(f"    μ = {mu:<6g}: {'수렴' if ok else '실패'} ({info.iterations} 회)")
        if ok:
            best = (mu, info)
            break
    mu_c, info_c = best

    # ---------------- (2) 논문 방식 + 적응 이완 μ0 = 0.2 ----------------
    Y_a, info_a = run(0.2, lag=True, adaptive=True)
    phys_a = is_physical(Y_a, info_a)
    print(f"[2] 논문 방식 + 적응 이완(μ0=0.2): {'수렴' if info_a.converged else '실패'}"
          f" ({info_a.iterations} 회), 물리적 해: {'예' if phys_a else '아니오'}"
          f"  (최소 장력 {Y_a[:, c2.T_].min():.0f} N, 최저 절점 z = {Y_a[:, c2.Z].min():.3f} m)")

    # ---------------- (3) 이 코드 기본: 해저면 강성을 자코비안에 포함 ----------------
    Y_n, info_n = run(1.0, lag=False, adaptive=True)
    print(f"[3] 위치 포함 뉴턴(해저면 강성 포함) + 적응 이완(μ0=1): {info_n.iterations} 회,"
          f" 물리적 해: {'예' if is_physical(Y_n, info_n) else '아니오'}")
    print(f"    상단 장력 {c2.total_tension(Y_ref[-1]):.1f} N")

    # ---------------- 그림 ----------------
    fig, axs = plt.subplots(2, 1, figsize=(7, 8))
    ax = axs[0]
    it = lambda info: np.arange(1, info.iterations + 1)
    ax.semilogy(it(info_c), info_c.sigma, "k--", lw=1.2,
                label=f"paper style (lagged seabed), constant μ = {mu_c:g}")
    lab_a = "paper style, adaptive μ0 = 0.2" + ("" if phys_a else "  → spurious equilibrium")
    ax.semilogy(it(info_a), info_a.sigma, "-", color="0.55", lw=1.0, label=lab_a)
    ax.semilogy(it(info_n), info_n.sigma, "r-o", ms=3, lw=1.5,
                label="this code (seabed in Jacobian), adaptive μ0 = 1")
    ax.axhline(TOL, color="k", lw=0.6, ls=":")
    ax.set_xlim(0, max(1000, info_c.iterations + 50))
    ax.set_ylim(1e-3 / 3, 30)
    ax.set_xlabel("Iteration Number")
    ax.set_ylabel("Error σ (eq. 39)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Fig. 2  Static solution of a mooring with bottom contact")

    ax = axs[1]
    ax.plot(it(info_a), info_a.mu, "-", color="0.55", label="paper style, adaptive μ0 = 0.2")
    ax.plot(it(info_c), info_c.mu, "k--", label=f"paper style, constant μ = {mu_c:g}")
    ax.set_xlim(0, max(1000, info_c.iterations + 50))
    ax.set_ylim(0, 0.2)
    ax.set_xlabel("Iteration Number")
    ax.set_ylabel("Relaxation Factor μ")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(OUT, "fig02_adaptive_relaxation.png")
    fig.savefig(path, dpi=150)
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
