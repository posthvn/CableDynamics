"""
검증: 정적 솔버를 '현수선(catenary) 해석해' 와 비교한다.

    python check_catenary.py

같은 높이의 두 점(간격 D = 40 m)에 길이 L = 50 m 체인을 걸었을 때 (해류 없음)
해석해는
    z(x) = a [cosh((x - D/2)/a) - cosh(D/(2a))],   2a sinh(D/(2a)) = L,   a = H/w
    끝단 장력 T_end = w √(a² + (L/2)²)
이다 (신축·굽힘 무시).  그래서 비교에는 체인의 무게·직경은 그대로 두고 EA 를 매우 크게,
EI 를 매우 작게 한 '이상 체인(ideal chain)' 을 쓴다.  실제 체인 물성(EA = 6.44e7 N,
EI = 10 N m²)으로 풀면 늘어남·굽힘 때문에 해석해와 약 0.03 N (3e-5) 다르다 — 이것은
이산화 오차가 아니라 해석해에 없는 물리 효과다.

초기값은 일부러 엉성한 포물선으로 주고, 뉴턴 반복이 해석해로 가는지,
절점 간격 Δs 를 줄이면 오차가 Δs² 로 줄어드는지(2차 정확도) 확인한다.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import cable2d as c2
from materials import TRAWLER_CHAIN, Material, Segment, build_mesh
from solver import BoxCableSolver

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
D, L = 40.0, 50.0
W = TRAWLER_CHAIN.wet_weight
C = TRAWLER_CHAIN
IDEAL_CHAIN = Material("ideal chain (EA→∞, EI→0)", 1e11, 0.01, 0.1, C.mass, C.added_mass,
                       C.wet_weight, C.diameter, C.Cdn, C.Cdt)


def analytic():
    a = brentq(lambda a: 2 * a * np.sinh(D / (2 * a)) - L, 1.0, 1e4)
    x = np.linspace(0, D, 401)
    z = a * (np.cosh((x - D / 2) / a) - np.cosh(D / (2 * a)))
    return a, x, z, W * np.sqrt(a ** 2 + (L / 2) ** 2)


def parabola_guess(mesh):
    """엉성한 초기값: 처짐 h 인 포물선, 장력은 일정."""
    s = mesh.s
    h = np.sqrt(3 * D * (L - D) / 8)           # 포물선 길이 ≈ D + 8h²/(3D) = L
    x = D * s / L
    z = -4 * h * (x / D) * (1 - x / D)
    Y = np.zeros((mesh.n_nodes, c2.Cable2D.N))
    Y[:, c2.X], Y[:, c2.Z] = x, z
    dzdx = -4 * h / D * (1 - 2 * x / D)
    Y[:, c2.PHI] = np.arctan2(1.0, dzdx)       # φ: 연직(위)에서 잰 접선 각
    Y[:, c2.T_] = W * L / 2
    return Y


def solve(ds, verbose=False, material=IDEAL_CHAIN):
    mesh = build_mesh([Segment(material, L, ds)])
    model = c2.Cable2D()                        # 해류·해저면 없음
    sol = BoxCableSolver(model, mesh)
    Y, info = sol.solve_static(parabola_guess(mesh), model.bc_anchor(0.0, 0.0),
                               model.bc_top_position(D, 0.0), verbose=verbose)
    assert info.converged
    return mesh, Y, info


def main():
    os.makedirs(OUT, exist_ok=True)
    a, xa, za, T_end = analytic()
    print(f"해석해: a = H/w = {a:.4f} m, 끝단 장력 {T_end:.3f} N, 최대 처짐 {-za.min():.4f} m")
    print("\n[1] Δs = 1 m, 엉성한 포물선에서 출발한 뉴턴 반복 (σ: 식 39 의 오차)")
    mesh, Y, info = solve(1.0, verbose=True)

    print("\n[2] 절점 간격에 따른 오차 (2차 정확도면 Δs 를 반으로 → 오차 1/4)")
    rows = []
    for ds in [2.0, 1.0, 0.5, 0.25, 0.125]:
        mesh, Y, info = solve(ds)
        T_num = c2.total_tension(Y[-1])
        sag = -Y[:, c2.Z].min()
        rows.append((ds, abs(T_num - T_end), abs(sag + za.min())))
        print(f"  Δs = {ds:5.2f} m: 끝단 장력 {T_num:9.3f} N (오차 {rows[-1][1]:.2e}),"
              f" 처짐 {sag:.4f} m (오차 {rows[-1][2]:.2e}), 뉴턴 {info.iterations} 회")
    r = np.array(rows)
    print("  수렴 차수 (장력):", np.round(np.log2(r[:-1, 1] / r[1:, 1]), 2))
    _, Yr, _ = solve(0.125, material=TRAWLER_CHAIN)
    print(f"  (참고) 실제 체인 물성, Δs = 0.125 m: 끝단 장력 {c2.total_tension(Yr[-1]):.3f} N"
          " — 늘어남·굽힘 효과만큼 해석해와 다름")

    mesh, Y, _ = solve(1.0)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(xa, za, "k-", lw=2, label="analytic catenary")
    axs[0].plot(Y[:, c2.X], Y[:, c2.Z], "ro", ms=3, label="this code (Δs = 1 m)")
    g = parabola_guess(mesh)
    axs[0].plot(g[:, c2.X], g[:, c2.Z], "b--", lw=1, label="initial guess (parabola)")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("x (m)")
    axs[0].set_ylabel("z (m)")
    axs[0].legend(fontsize=8)
    axs[0].set_title("Hanging chain: static solution")
    axs[1].loglog(r[:, 0], r[:, 1], "ko-", label="|T_end error|")
    axs[1].loglog(r[:, 0], r[0, 1] * (r[:, 0] / r[0, 0]) ** 2, "k:", label="slope 2 (Δs²)")
    axs[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[1].set_xticks(r[:, 0], [f"{v:g}" for v in r[:, 0]])
    axs[1].set_xlabel("Δs (m)")
    axs[1].set_ylabel("error (N)")
    axs[1].legend(fontsize=8)
    axs[1].set_title("Spatial convergence")
    for ax in axs:
        ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "check_catenary.png"), dpi=150)
    print("저장: results/check_catenary.png")


if __name__ == "__main__":
    main()
