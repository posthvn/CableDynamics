"""
그림 6, 7 재현 (근사): 심해 역현수선(inverse catenary) S-tether 계류 (논문 7.2절, 부록 A.2).

    python fig06_07_deepwater_mooring.py              # 정적 형상 + Box / λ∞=-0.5 (Δt=0.5 s, 600 s)
    python fig06_07_deepwater_mooring.py --ref        # + λ∞=-0.5, Δt=0.1 s 기준해 (시간이 더 걸림)
    python fig06_07_deepwater_mooring.py --ds 10      # 논문과 같은 EOM 절점 간격 10 m (아래 [격자] 참고)
    python fig06_07_deepwater_mooring.py --replot     # 저장된 결과로 그림만

[문제 설정 — 논문 7.2절, 부록 A.2]
  수심 1860 m (Monterey Bay).  앵커부터:
    체인 5 m - Vectran EOM 30 m - (AUV 도킹 스테이션) - Vectran 15 m (대형 플로트 3개)
    - Vectran 235 m - Vectran 80 m (대형 플로트 5개) - Vectran 1050 m
    - 종단부 체인 3 m - 외장(armored) EOM 750 m (중형 플로트 17개, 40 m 간격)
    - 스너버 호스 16 m - 수면 부이
  해류: 표 2 의 연직 분포.  파랑: Hs 9.8 m, Tp 16 s.
  부이는 '연직으로만' 움직인다 (논문: "surface buoy was allowed to move only in the
  vertical direction").  → 상단 절점: 수평속도 0, 연직속도 = 파면 상승속도 dη/dt.
  절점 간격: 체인·스너버 1 m, EOM 케이블 5 m (논문은 10 m — 아래 [격자]).

[논문 결과 (그림 7, Δt = 0.5 s)]
  Box (λ∞=-1) : 평균장력이 370 s 까지 계속 올라 평균 16,340 N (정적 8350 N 의 2배),
                표준편차 3410 N.
  λ∞ = -0.5  : 평균 8770 N, 표준편차 2920 N.   (수렴값: 평균 8350 N, 표준편차 2910 N)

[가정 — 논문에 없는 것들]
  * AUV 도킹 스테이션의 물성이 없다 → 생략 (중성부력 점으로 간주).
  * 플로트는 붙은 구간에 고르게 펴 발랐다 (smeared).  17개 중형 플로트는
    외장 EOM 의 20~700 m 구간(각 플로트가 40 m 씩 담당)에 펴 바른다.
  * 부이의 수평 위치(앵커로부터의 거리)가 없다 → 정적 상단 장력이 논문의 8350 N 이
    되도록 찾는다.
  * 파랑 스펙트럼 형태가 없다 → Bretschneider, 성분 120개, 난수 위상(seed 고정),
    처음 30 s 동안 진폭을 서서히 키움 (waves.py).
  * 바람(20 m/s) 은 부이 수평위치가 고정이므로 케이블에 영향이 없어 생략.
  * 해저면: k = 1e5 N/m², b = 0 (앵커 근처 체인만 닿을 수 있음).
  * 부이는 수면을 그대로 따라간다 (부이 자체의 동역학 무시).

[격자 — 논문과 다르게 EOM 케이블 절점 간격을 5 m 로 둔 이유]
  큰 파의 골에서 부이가 빨리 내려가면, 위쪽 플로트 묶음 바로 위 Vectran 구간
  (s ≈ 350~460 m) 의 장력이 거의 0 이 된다.  Vectran 은 EI = 0.14 N·m² 라 굽힘이
  아무 역할을 못 하므로, 절점마다 각도가 130~190° 씩 뒤집히는 톱니(zig-zag) 모양이
  생긴다.  식 (13) 처럼 위치식의 (1+ε)(sinφ, cosφ) 를 절점 평균하면 그런 요소는 길이가
  짧아진 것처럼 적분되어, 형상을 적분한 상단 위치가 3~4 s 동안 수십 m 내려갔다가
  대부분 돌아온다.  매번 1~1.5 m 씩 덜 돌아오므로 부이를 몇 m 내린 것과 같아져
  평균 장력이 낮아진다 (상단 1 m 당 약 -190 N).
                        Δt = 0.5 s                          Δt = 0.1 s (기준해)
    Δs = 10 m (논문) : 처짐 최대 -39 m, 끝 -4.9 m, 7,754 N    -32 m, -5.0 m, 7,819 N (-6.4 %)
    Δs =  5 m (기본) : 처짐 최대  -9 m, 끝 -1.8 m, 8,463 N    -12 m, -3.9 m, 8,069 N (-3.4 %)
  (λ∞ = -0.5, 평균 장력, 정적값 8,350 N.  README 5절 6번)
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

import cable2d as c2
import generalized_alpha as ga
from materials import (ARMORED_EOM, LARGE_FLOAT, MEDIUM_FLOAT, SNUBBER, TRAWLER_CHAIN,
                       VECTRAN_EOM, Segment, build_mesh, describe)
from solver import BoxCableSolver
from waves import RandomWave

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

DEPTH = 1860.0                       # 수심 [m]
T_STATIC_TARGET = 8350.0             # 논문의 정적(수렴) 상단 장력 [N]
CURRENT_DEPTH = np.array([0, 50, 100, 150, 200, 250, 300, 1860.0])      # 표 2
CURRENT_SPEED = np.array([0.70, 0.63, 0.56, 0.50, 0.50, 0.45, 0.25, 0.12])
T_END = 600.0
DT = 0.5
DS_CABLE = 5.0                       # EOM 케이블 절점 간격 [m] (논문 10 m, 위 [격자] 참고)
WAVE_DEPTH_CUT = 600.0               # 이보다 깊으면 파랑 유속 무시 (e^{-kd} ≈ 0)


def make_mesh(ds_cable=DS_CABLE, ds_fine=1.0):
    """부록 A.2 (앵커에서 시작)."""
    return build_mesh([
        Segment(TRAWLER_CHAIN, 5.0, ds_fine, label="1/2-inch chain 5 m"),
        Segment(VECTRAN_EOM, 30.0, ds_cable, label="Vectran EOM 30 m"),
        Segment(VECTRAN_EOM, 15.0, ds_cable, floats=((LARGE_FLOAT, 3),),
                label="Vectran 15 m + 3 large floats"),
        Segment(VECTRAN_EOM, 235.0, ds_cable, label="Vectran EOM 235 m"),
        Segment(VECTRAN_EOM, 80.0, ds_cable, floats=((LARGE_FLOAT, 5),),
                label="Vectran 80 m + 5 large floats"),
        Segment(VECTRAN_EOM, 1050.0, ds_cable, label="Vectran EOM 1050 m"),
        Segment(TRAWLER_CHAIN, 3.0, ds_fine, label="termination chain 3 m"),
        Segment(ARMORED_EOM, 20.0, ds_cable, label="Armored EOM 20 m"),
        Segment(ARMORED_EOM, 680.0, ds_cable, floats=((MEDIUM_FLOAT, 17),),
                label="Armored EOM 680 m + 17 medium floats"),
        Segment(ARMORED_EOM, 50.0, ds_cable, label="Armored EOM 50 m"),
        Segment(SNUBBER, 16.0, ds_fine, label="snubber hose 16 m"),
    ])


def mean_current(z):
    """표 2: 깊이(= DEPTH - z) 에 따른 해류 속도 (+x 방향)."""
    return np.interp(DEPTH - z, CURRENT_DEPTH, CURRENT_SPEED)


def make_model(wave: RandomWave | None = None):
    def current(x, z, t):
        uh = mean_current(z)
        uv = np.zeros_like(z)
        if wave is not None:
            d = DEPTH - z
            m = d < WAVE_DEPTH_CUT
            if np.any(m):
                uw, vw = wave.velocity(x[m], d[m], t)
                uh = uh.copy()
                uh[m] += uw
                uv[m] += vw
        return uh, uv
    return c2.Cable2D(current=current, bottom=c2.Bottom(0.0, 1.0e5, 0.0), T_ref=1.0e4)


def solve_static(mesh, x_top, Y_guess=None):
    model = make_model()
    sol = BoxCableSolver(model, mesh)
    if Y_guess is None:
        Y_guess = c2.catenary_guess(mesh, x_top, DEPTH)
    Y, info = sol.solve_static(Y_guess, model.bc_anchor(), model.bc_top_position(x_top, DEPTH),
                               max_iter=300)
    return Y, info


def find_offset(mesh):
    """정적 상단 장력 = 8350 N 이 되는 부이의 수평 위치 (Brent 근찾기)."""
    cache = {}

    def f(x_top):
        Yg = None
        if cache:                                   # 가장 가까운 이전 해를 초기값으로
            xb = min(cache, key=lambda v: abs(v - x_top))
            Yg = cache[xb].copy()
            Yg[:, c2.X] *= x_top / xb
        Y, info = solve_static(mesh, x_top, Yg)
        if not info.converged:
            Y, info = solve_static(mesh, x_top)
        assert info.converged, f"정적 해 실패 (x_top = {x_top})"
        cache[x_top] = Y
        T = c2.total_tension(Y[-1])
        print(f"    부이 수평위치 {x_top:7.1f} m → 상단 장력 {T:8.1f} N  (뉴턴 {info.iterations} 회)")
        return T - T_STATIC_TARGET

    x_top = brentq(f, 1000.0, 1140.0, xtol=0.05)
    xb = min(cache, key=lambda v: abs(v - x_top))
    return x_top, cache[xb]


def run_dynamic(mesh, Y_static, x_top, scheme, dt, label, t_end=T_END):
    wave = RandomWave()
    model = make_model(wave)
    sol = BoxCableSolver(model, mesh, scheme=scheme)
    bcR = model.bc_top_velocity(lambda t: (0.0, wave.elevation_rate(x_top, t)))   # 식 (34)
    res = sol.simulate(Y_static, 0.0, t_end, dt, model.bc_anchor(), bcR,
                       progress_every=100.0, label=label)
    return dict(t=res.t, T_top=c2.total_tension(res.Y[:, -1]),
                eta=np.array([wave.elevation(x_top, t) for t in res.t]),
                z_top=res.Y[:, -1, c2.Z],
                failed_at=-1.0 if res.failed_at is None else res.failed_at,
                reductions=res.stats["reductions"], wall=res.stats["wall_time"])


def plot_fig6(mesh, Y, x_top, suffix=""):
    fig, ax = plt.subplots(figsize=(6.5, 7))
    ax.plot(Y[:, c2.X], Y[:, c2.Z] - DEPTH, "k-", lw=1.6)
    has_float = np.array([len(seg.floats) > 0 for seg in mesh.segments])
    flo = has_float[mesh.seg_of_elem]               # 플로트를 펴 바른 요소
    xm = 0.5 * (Y[:-1, c2.X] + Y[1:, c2.X])
    zm = 0.5 * (Y[:-1, c2.Z] + Y[1:, c2.Z]) - DEPTH
    ax.plot(xm[flo], zm[flo], "o", color="tab:orange", ms=4, label="sections with floats")
    ax.axhline(0, color="b", lw=0.8)
    ax.axhline(-DEPTH, color="k", lw=2)
    ax.plot([x_top], [0], "ks", ms=9, label="surface buoy")
    ax.set_xlabel("Horizontal distance from anchor (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(f"Fig. 6  S-tether mooring, static shape (top tension {T_STATIC_TARGET:.0f} N)")
    ax.set_ylim(-DEPTH - 80, 80)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig06_deepwater_static{suffix}.png"), dpi=150)


def plot_fig7(R, ds_cable=DS_CABLE, suffix=""):
    keys = [("box", "λ∞ = -1.0 (Box), Δt = 0.5 s"), ("l05", "λ∞ = -0.5, Δt = 0.5 s"),
            ("ref", "λ∞ = -0.5, Δt = 0.1 s (reference)")]
    keys = [k for k in keys if k[0] in R]
    fig, axs = plt.subplots(len(keys), 1, figsize=(7.5, 2.9 * len(keys)), sharex=True)
    top = max(3.0e4, 1.05 * max(R[k]["T_top"].max() for k, _ in keys))   # 논문 그림은 0 ~ 3e4 N
    for ax, (key, lab) in zip(np.atleast_1d(axs), keys):
        r = R[key]
        ax.plot(r["t"], r["T_top"], "k-", lw=0.7)
        ax.text(0.02, 0.88, f"{lab}   (T_m = {r['T_top'].mean():,.0f} N,"
                f" σ_T = {r['T_top'].std():,.0f} N)", transform=ax.transAxes, fontsize=9,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_ylim(0, top)
        ax.set_ylabel("Tension (N)")
        ax.grid(alpha=0.25)
        if r["failed_at"] >= 0:
            ax.axvline(r["failed_at"], color="r")
    np.atleast_1d(axs)[-1].set_xlabel("Time (s)")
    np.atleast_1d(axs)[-1].set_xlim(0, max(r["t"][-1] for r in R.values()))
    np.atleast_1d(axs)[0].set_title("Fig. 7  Tension at the surface buoy, deepwater S-tether mooring"
                                    f"  (EOM Δs = {ds_cable:g} m)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"fig07_deepwater_tension{suffix}.png"), dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", action="store_true", help="Δt = 0.1 s 기준해도 계산")
    ap.add_argument("--tend", type=float, default=T_END, help="해석 시간 [s]")
    ap.add_argument("--ds", type=float, default=DS_CABLE,
                    help="EOM 케이블 절점 간격 [m] (기본 5, 논문 10)")
    ap.add_argument("--replot", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    suffix = "" if args.ds == DS_CABLE else f"_ds{args.ds:g}"      # 기본 격자가 아니면 파일 이름에 표시
    store = os.path.join(OUT, f"deepwater_results{suffix}.npz")

    mesh = make_mesh(ds_cable=args.ds)
    print(describe(mesh))
    w = RandomWave()
    print(f"파랑: Hs = {w.Hs} m (이산 스펙트럼 4√m0 = {w.Hs_check:.2f} m), Tp = {w.Tp} s")
    print("정적 해: 상단 장력이 8350 N 이 되는 부이 위치 찾기")
    x_top, Ys = find_offset(mesh)
    print(f"  → 부이 수평위치 {x_top:.1f} m, 상단 장력 {c2.total_tension(Ys[-1]):.1f} N,"
          f" 최저 절점 높이 {Ys[:, c2.Z].min():.1f} m")
    plot_fig6(mesh, Ys, x_top, suffix)

    if args.replot and os.path.exists(store):
        raw = np.load(store, allow_pickle=True)
        R = {k: raw[k].item() for k in raw.files}
    else:
        R = {}
        runs = [("box", ga.BOX, DT), ("l05", ga.LAMBDA_M05, DT)]
        if args.ref:
            runs.append(("ref", ga.LAMBDA_M05, 0.1))
        for key, scheme, dt in runs:
            R[key] = run_dynamic(mesh, Ys, x_top, scheme, dt, f"{scheme.name}, Δt={dt}", args.tend)
        np.savez(store, **{k: np.array(v, dtype=object) for k, v in R.items()})

    print("\n[요약]  논문: Box 16,340 / 3410 N,  λ∞=-0.5 8770 / 2920 N,  수렴값 8350 / 2910 N")
    for key, r in R.items():
        fail = f", {r['failed_at']:.1f} s 에서 실패" if r["failed_at"] >= 0 else ""
        late = r["t"] >= r["t"][-1] - 230
        dev = r["z_top"] - (DEPTH + r["eta"])        # 형상을 적분한 상단 높이 - 부이 높이
        print(f"  {key:4s}: 평균 {r['T_top'].mean():8.0f} N, 표준편차 {r['T_top'].std():7.0f} N,"
              f" 마지막 230 s 평균 {r['T_top'][late].mean():8.0f} N,"
              f" 상단 위치 어긋남 최대 {dev.min():6.1f} m / 마지막 {dev[-1]:5.1f} m,"
              f" Δt 축소 {r['reductions']} 회, 계산 {r['wall']:.0f} s{fail}")
    plot_fig7(R, args.ds, suffix)
    print(f"저장: results/fig06_deepwater_static{suffix}.png, fig07_deepwater_tension{suffix}.png")


if __name__ == "__main__":
    main()
