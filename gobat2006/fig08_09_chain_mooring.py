"""
그림 8, 9 재현: 얕은 수심 전-체인(all-chain) 계류 (논문 7.3절, 부록 A.3).

    python fig08_09_chain_mooring.py               # 그림 8 + 그림 9 + 적응 격자 비교 (약 25분, 대부분 Box)
    python fig08_09_chain_mooring.py --dense       # + 4배 조밀한 균일 격자(0.125 m) 비교 (추가 약 5분)
    python fig08_09_chain_mooring.py --tend 100    # 앞 100 s 만 (빠른 확인용)
    python fig08_09_chain_mooring.py --replot      # 저장된 결과(results/*.npz) 로 그림만 다시

[문제 설정 — 논문 7.3절, 부록 A.3]
  앵커 - 체인 45 m - AxPack - 체인 3.5 m - AxPack - 체인 7 m - AxPack - 체인 23 m - 수면 부이
  균일 해류 0.5 m/s.  상단 절점 위치는 그림 8 에서 읽은 (46.5 m, 42 m).
  상단 절점에 연직 정현 운동 (진폭 2.0 m, 주기 8.0 s) 을 '속도' 경계조건(식 34)으로 부과:
      수평속도 = 0,  연직속도 = A ω cos(ω t)      (t = 0 에 정적 형상에서 출발)
  기본 Δt = 0.1 s, 300 s, 균일 절점 간격 0.5 m.

[논문의 결론 (그림 9)]
  * Box method (λ∞ = -1)   : 수치감쇠가 없어 착저(touchdown)에서 생긴 고주파 잡음이
                              계속 커지다가 약 255 s 에 적응 Δt 한계로 실패.
  * 후진차분 (BD)           : 안정하지만 1차 정확도라 최대 장력이 꾸준히 증가.
  * λ∞ = -0.5             : 2차 정확도 + 수치감쇠 → 안정하고 일관된 해 (≈1200~2100 N).
  * 적응 격자(c_w = 20)    : 장력 골(trough)의 잡음이 크게 줄고 착저부 평균장력이 약 6% 증가.
                              균일 격자를 4배 조밀하게 해야 같은 해에 수렴.

[가정 — 논문에 없는 값]
  해저면 강성 k, 감쇠 b 는 논문에 없다.  기본값 k = 1e5 N/m², b = 0 (README 참고).
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import adaptive_mesh as am
import cable2d as c2
import generalized_alpha as ga
from materials import AXPACK, TRAWLER_CHAIN, Segment, build_mesh, describe
from solver import BoxCableSolver

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

U_CURRENT = 0.5                  # 균일 해류 [m/s]
X_TOP, Z_TOP = 46.5, 42.0        # 상단 절점 (그림 8 에서 읽음)
WATER_LINE = 43.5                # 그림 8 의 수면 높이 (해저면 기준)
AMP, PERIOD = 2.0, 8.0           # 상단 연직운동 진폭 [m], 주기 [s]
OMEGA = 2 * np.pi / PERIOD
K_BOT, B_BOT = 1.0e5, 0.0        # 해저면 강성 [N/m^2], 감쇠 [N s/m^2] (가정)
DT = 0.1                         # 기본 시간간격 [s]
DS = 0.5                         # 균일 절점 간격 [m]
CW = 20.0                        # 적응 격자 가중치 (논문 값)
T_STAT = 50.0                    # 통계(평균·잡음)는 이 시각 이후로 (시작 과도응답 제외)


def make_mesh(ds=DS):
    """부록 A.3 의 구성 (앵커에서 시작)."""
    return build_mesh([
        Segment(TRAWLER_CHAIN, 45.0, ds, label="1/2-inch trawler chain 45.0 m"),
        Segment(AXPACK, 0.76, ds, label="AxPack #1"),
        Segment(TRAWLER_CHAIN, 3.5, ds, label="1/2-inch trawler chain 3.5 m"),
        Segment(AXPACK, 0.76, ds, label="AxPack #2"),
        Segment(TRAWLER_CHAIN, 7.0, ds, label="1/2-inch trawler chain 7.0 m"),
        Segment(AXPACK, 0.76, ds, label="AxPack #3"),
        Segment(TRAWLER_CHAIN, 23.0, ds, label="1/2-inch trawler chain 23.0 m"),
    ])


def make_model():
    bottom = c2.Bottom(z_bot=0.0, k=K_BOT, b=B_BOT)
    return c2.Cable2D(current=lambda x, z, t: (U_CURRENT + 0 * x, 0 * x), bottom=bottom)


def signed_tension(Y):
    """전체 장력 √(T²+S_n²) 에 T 의 부호를 붙인 값 (압축이면 음수, 논문 그림 9 상단처럼)."""
    return np.sign(Y[..., c2.T_]) * c2.total_tension(Y)


def static_solution(mesh, model):
    """정적 평형 (그림 8).  초기값: 해저면에 놓인 부분 + 현수선."""
    sol = BoxCableSolver(model, mesh)
    Y0 = c2.catenary_guess(mesh, X_TOP, Z_TOP, bottom=model.bottom)
    Y, info = sol.solve_static(Y0, model.bc_anchor(), model.bc_top_position(X_TOP, Z_TOP))
    assert info.converged, "정적 해가 수렴하지 않음"
    return Y, info


def touchdown_s(mesh, Y):
    """정적 해의 착저점(체인이 해저면에서 떨어지는 곳)의 s."""
    j = int(np.argmax(Y[:, c2.Z] > 0.0))
    return mesh.s[j]


def run_dynamic(mesh, Y_static, scheme, t_end, label):
    model = make_model()
    sol = BoxCableSolver(model, mesh, scheme=scheme)
    bcR = model.bc_top_velocity(lambda t: (0.0, AMP * OMEGA * np.cos(OMEGA * t)))   # 식 (34)
    res = sol.simulate(Y_static, 0.0, t_end, DT, model.bc_anchor(), bcR,
                       progress_every=50.0, label=label)
    T_all = signed_tension(res.Y)                    # (nt, n)
    m = res.t >= min(T_STAT, 0.5 * res.t[-1])
    return dict(t=res.t, T_top=T_all[:, -1], z_top=res.Y[:, -1, c2.Z],
                T_mean=T_all[m].mean(axis=0), s=mesh.s,
                failed_at=-1.0 if res.failed_at is None else res.failed_at,
                reductions=res.stats["reductions"], max_level=res.stats["max_level_used"],
                wall=res.stats["wall_time"], n_nodes=mesh.n_nodes)


def second_difference(T):
    """2계 차분 T[i+1] - 2T[i] + T[i-1]  (길이 = len(T), 양 끝은 0).

    주기 8 s 인 실제 장력 신호는 Δt = 0.1 s 에서 2계 차분이 거의 0 이다
    (진폭 600 N 의 기본파 → 600·(2π·0.1/8)² ≈ 0.4 N). 반면 매 스텝 튀는 수치 잡음은
    그대로 남으므로, 신호를 거르지 않고 잡음만 보는 간단한 고역 통과 필터가 된다."""
    d2 = np.zeros_like(T)
    d2[1:-1] = T[2:] - 2.0 * T[1:-1] + T[:-2]
    return d2


def hf_noise(r):
    """상단 장력의 고주파(수치) 잡음 척도.
    초기 과도구간 이후, 장력의 골(trough: 하위 30 %, 체인이 바닥에 닿는 시점) 에서
    2계 차분의 RMS 와 최대 절대값을 돌려준다."""
    t, T = r["t"], r["T_top"]
    if len(t) < 50:
        return np.nan, np.nan
    d2 = second_difference(T)
    m = t >= min(T_STAT, 0.5 * t[-1])
    m[[0, -1]] = False
    trough = m & (T < np.percentile(T[m], 30))
    return float(np.sqrt(np.mean(d2[trough] ** 2))), float(np.abs(d2[trough]).max())


# ----------------------------------------------------------------------
# 그림
# ----------------------------------------------------------------------
def plot_fig8(mesh, Y):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(Y[:, c2.X], Y[:, c2.Z], "k-", lw=2.2)
    is_ax = mesh.props["w"] > 50.0                       # AxPack 요소
    xm = 0.5 * (Y[:-1, c2.X] + Y[1:, c2.X])
    zm = 0.5 * (Y[:-1, c2.Z] + Y[1:, c2.Z])
    ax.plot(xm[is_ax], zm[is_ax], "s", color="tab:red", ms=4, label="AxPack")
    ax.axhline(WATER_LINE, color="k", ls="--", lw=1.0)
    ax.plot([10], [WATER_LINE + 1.8], "kv", ms=12, mfc="none")
    ax.text(52, 12, f"U = {U_CURRENT} m/s")
    ax.set_xlim(-10, 70)
    ax.set_ylim(-5, 60)
    ax.set_xlabel("Horizontal Offset (m)")
    ax.set_ylabel("Height above bottom (m)   [paper: 'Depth']")
    ax.set_title("Fig. 8  Static configuration, all-chain shallow-water mooring")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig08_chain_static.png"), dpi=150)


def plot_fig9(R, t_end):
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 8.5), sharex=True)
    for ax, key, lab in [(axs[0], "box", "λ∞ = -1.0 (Box method)"),
                         (axs[1], "bd", "Backward differences"),
                         (axs[2], "l05", "λ∞ = -0.5")]:
        r = R[key]
        ax.plot(r["t"], r["T_top"], "k-", lw=0.6)
        if key == "box":
            lim = max(4000.0, 1.1 * np.abs(r["T_top"][r["t"] > 1.0]).max())
            ax.set_ylim(-lim, lim)
        else:
            ax.set_ylim(0, 4000)
        if r["failed_at"] >= 0:
            ax.axvline(r["failed_at"], color="r", lw=1)
            ax.text(r["failed_at"], ax.get_ylim()[1] * 0.8, "  failed", color="r")
        ax.text(0.02, 0.88, lab, transform=ax.transAxes, style="italic")
        ax.set_ylabel("Tension (N)")
        ax.grid(alpha=0.25)
    axs[-1].set_xlim(0, t_end)
    axs[-1].set_xlabel("Time (s)")
    axs[0].set_title(f"Fig. 9  Total tension at the top node (Δt = {DT} s, uniform Δs = {DS} m)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig09_chain_tension.png"), dpi=150)


def plot_mesh_comparison(R, s_td):
    keys = [k for k in ("l05", "l05_adapt", "l05_dense") if k in R]
    labels = {"l05": f"uniform Δs = {DS} m", "l05_adapt": f"adaptive c_w = {CW:g}",
              "l05_dense": f"uniform Δs = {DS / 4} m (4x)"}
    styles = {"l05": dict(color="0.55", lw=0.9), "l05_adapt": dict(color="k", lw=1.0),
              "l05_dense": dict(color="tab:red", lw=1.0, ls="--")}
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 9.5))
    t_end = R["l05"]["t"][-1]
    t0 = max(0.0, t_end - 32.0)
    for k in keys:                                        # (a) 마지막 4 주기
        r = R[k]
        m = r["t"] >= t0
        axs[0].plot(r["t"][m], r["T_top"][m], label=labels[k], **styles[k])
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Top tension (N)")
    axs[0].legend(fontsize=8)
    axs[0].set_title("λ∞ = -0.5 : effect of the spatial mesh")
    for k in keys:                                        # (b) 고주파 잡음
        r = R[k]
        m = r["t"] >= t0
        axs[1].plot(r["t"][m], second_difference(r["T_top"])[m],
                    label=labels[k], **styles[k])
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("T(i+1) - 2T(i) + T(i-1)  (N)")
    axs[1].set_title("numerical noise (2nd difference of the top tension)", fontsize=10)
    axs[1].legend(fontsize=8)
    for k in keys:                                        # (c) 시간평균 장력 분포
        r = R[k]
        axs[2].plot(r["s"], r["T_mean"], label=labels[k], **styles[k])
    if "l05_adapt" in R:
        s_a = R["l05_adapt"]["s"]
        axs[2].plot(s_a, np.full_like(s_a, axs[2].get_ylim()[0]), "|", color="k", ms=8,
                    label="adaptive mesh nodes")
    axs[2].axvline(s_td, color="b", lw=0.8, ls=":")
    axs[2].text(s_td, axs[2].get_ylim()[1] * 0.95, " static touchdown", color="b", va="top")
    axs[2].set_xlim(max(0, s_td - 20), s_td + 25)
    axs[2].set_xlabel("Arc length from anchor s (m)")
    axs[2].set_ylabel("Time-mean tension (N)")
    axs[2].legend(fontsize=8, loc="upper left")
    for ax in axs:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig09b_chain_mesh_comparison.png"), dpi=150)


def summary(R, Y_static, s_td):
    print("\n[요약]  (논문 값은 그림에서 읽은 근사치)")
    print(f"  정적 상단 장력        : {c2.total_tension(Y_static[-1]):8.1f} N")
    print(f"  정적 착저점           : s = {s_td:.1f} m 부근 (그림 8: x ≈ 35 m)")
    for key, name in [("box", "Box (λ∞=-1)"), ("bd", "BD"), ("l05", "λ∞=-0.5"),
                      ("l05_adapt", "λ∞=-0.5 적응격자"), ("l05_dense", "λ∞=-0.5 4배격자")]:
        if key not in R:
            continue
        r = R[key]
        t, T = r["t"], r["T_top"]
        m = t >= min(T_STAT, 0.5 * t[-1])
        early = m & (t < min(T_STAT + 40, t[-1]))
        late = t >= t[-1] - 40
        rms, mx = hf_noise(r)
        fail = f"{r['failed_at']:.1f} s 에서 실패" if r["failed_at"] >= 0 else "완주"
        print(f"  {name:16s}: 1~99% 장력 {np.percentile(T[m], 1):7.0f} ~ {np.percentile(T[m], 99):7.0f} N,"
              f" 최대장력 {T[early].max():6.0f}(초반 40 s) → {T[late].max():6.0f}(마지막 40 s) N,"
              f" 골 잡음 RMS {rms:7.1f} N, 상단 z 이동 {r['z_top'][-1] - Z_TOP:+.2f} m,"
              f" Δt 축소 {r['reductions']} 회, {r['wall']:.0f} s, {fail}")
    if "l05_adapt" in R:
        Tu = np.interp(s_td, R["l05"]["s"], R["l05"]["T_mean"])
        Ta = np.interp(s_td, R["l05_adapt"]["s"], R["l05_adapt"]["T_mean"])
        print(f"  착저점 시간평균 장력: 균일 {Tu:.1f} N → 적응격자 {Ta:.1f} N"
              f" ({100 * (Ta / Tu - 1):+.1f} %, 논문: 약 +6 %)")
        if "l05_dense" in R:
            Td = np.interp(s_td, R["l05_dense"]["s"], R["l05_dense"]["T_mean"])
            print(f"                       4배 균일격자 {Td:.1f} N ({100 * (Td / Tu - 1):+.1f} %)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tend", type=float, default=300.0, help="해석 시간 [s]")
    ap.add_argument("--dense", action="store_true", help="4배 조밀 균일격자 비교도 계산")
    ap.add_argument("--no-adapt", action="store_true", help="적응 격자 비교 생략")
    ap.add_argument("--replot", action="store_true", help="저장된 결과로 그림만 다시")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    store = os.path.join(OUT, "chain_mooring_results.npz")

    mesh = make_mesh()
    model = make_model()
    Y_static, info = static_solution(mesh, model)
    s_td = touchdown_s(mesh, Y_static)
    plot_fig8(mesh, Y_static)
    print(describe(mesh))
    print(f"정적 해: 뉴턴 {info.iterations} 회, 상단 장력 {c2.total_tension(Y_static[-1]):.1f} N")

    if args.replot and os.path.exists(store):
        raw = np.load(store, allow_pickle=True)
        R = {k: raw[k].item() for k in raw.files}
    else:
        R = {}
        for key, scheme in [("box", ga.BOX), ("bd", ga.BACKWARD_DIFF), ("l05", ga.LAMBDA_M05)]:
            R[key] = run_dynamic(mesh, Y_static, scheme, args.tend, scheme.name)
        if not args.no_adapt:
            t0 = time.time()
            mesh_a = am.adapt(mesh, Y_static[:, c2.PHI], cw=CW)      # 식 (15)~(24)
            sol_a = BoxCableSolver(model, mesh_a)
            Ya, inf_a = sol_a.solve_static(am.remap(mesh, Y_static, mesh_a), model.bc_anchor(),
                                           model.bc_top_position(X_TOP, Z_TOP))
            d = np.diff(mesh_a.s)
            print(f"적응 격자: 절점 {mesh_a.n_nodes} 개, 간격 {d.min():.3f} ~ {d.max():.3f} m"
                  f" ({time.time() - t0:.1f} s)")
            R["l05_adapt"] = run_dynamic(mesh_a, Ya, ga.LAMBDA_M05, args.tend, "λ∞=-0.5, adaptive mesh")
        if args.dense:
            mesh_d = make_mesh(DS / 4)
            Yd, _ = static_solution(mesh_d, model)
            R["l05_dense"] = run_dynamic(mesh_d, Yd, ga.LAMBDA_M05, args.tend, "λ∞=-0.5, 4x mesh")
        np.savez(store, **{k: np.array(v, dtype=object) for k, v in R.items()})

    summary(R, Y_static, s_td)
    plot_fig9(R, R["l05"]["t"][-1])
    if "l05_adapt" in R or "l05_dense" in R:
        plot_mesh_comparison(R, s_td)
    print("저장: results/fig08_chain_static.png, fig09_chain_tension.png, fig09b_chain_mesh_comparison.png")


if __name__ == "__main__":
    main()
