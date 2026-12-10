"""
그림 3, 4, 5 재현: 예인 수평 배열의 고속 375° 원형 선회 (논문 7.1절).

    python fig03_05_towed_array.py            # 기본: Δt = 1 s, 절점 간격 1 m
    python fig03_05_towed_array.py --dt 2     # 더 빠르게
    python fig03_05_towed_array.py --replot   # 저장된 결과(results/*.npz) 로 그림만 다시

[문제 설정 — 논문 7.1절, 부록 A.1]
  예인선 9.52 m/s(18.5 knot) 직진 200 s → 반경 640 m 로 375° 원형 선회(440 s)
  → 직진 300 s.
    Case 1 : 선회 후 15° 방향으로 계속 직진 (원에 접선)
    Case 2 : 375° 선회를 마치는 순간 0° 방향으로 '순간적으로' 방향을 바꿈
  케이블: 예인선 - 723 m 예인케이블(음성부력) - 273.9 m 수평배열(중성부력)
         - 30.5 m 로프 드로그(약간 음성부력).  절점 간격 1 m (논문과 동일).
  Point A : 예인케이블 끝에서 8.2 m 하류(배열 안쪽) 지점 → 그림 4 의 수심.

[해석 순서]
  1) 정상 직진 예인의 정적 해: 예인선 고정 좌표계에서 물이 -9.52 m/s 로 흐르는 문제.
  2) 지구 고정 좌표계로 바꿔(속도 u,v,w 에 예인선 속도를 더함) 동적 해석 시작.
  3) 예인점은 매 시각 예인선 위치·속도로 구속 (경계조건 6개).
  4) 일반화-α: Box method(λ∞=-1) 와 λ∞=-0.5 비교.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cable3d as c3
import generalized_alpha as ga
from materials import ARRAY, ROPE_DROGUE, TOW_CABLE, Segment, build_mesh, describe
from solver import BoxCableSolver

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

U_SHIP = 9.52                       # [m/s]
R_TURN = 640.0                      # [m]
TURN_DEG = 375.0
T_STRAIGHT0 = 200.0                 # 선회 전 직진 시간 (t = -200 ~ 0)
T_TURN = np.radians(TURN_DEG) / (U_SHIP / R_TURN)    # = 440.0 s
T_END = T_TURN + 320.0              # 선회 후 직진 (그림 4, 5 는 약 760 s 까지)
L_ROPE, L_ARRAY, L_TOW = 30.5, 273.9, 723.0
S_ARRAY_HEAD = L_ROPE + L_ARRAY     # 배열 머리(예인케이블과 만나는 곳)의 s
S_POINT_A = S_ARRAY_HEAD - 8.2      # Point A
S_ARRAY_END = L_ROPE                # 배열 꼬리 끝(로프와 만나는 곳)


# ----------------------------------------------------------------------
# 예인선 궤적
# ----------------------------------------------------------------------
def ship_state(t: float, case: int):
    """시각 t 의 예인선 (위치, 속도).  t=-200 s 에 원점에서 +x 방향으로 출발."""
    x0 = U_SHIP * T_STRAIGHT0                     # 선회 시작점 x (=1904 m)
    om = U_SHIP / R_TURN                          # 선회 각속도
    if t <= 0.0:                                  # 처음 직진
        return np.array([x0 + U_SHIP * t, 0.0, 0.0]), np.array([U_SHIP, 0.0, 0.0])
    if t <= T_TURN:                               # 원형 선회 (반시계방향)
        p = om * t
        return (np.array([x0 + R_TURN * np.sin(p), R_TURN * (1 - np.cos(p)), 0.0]),
                U_SHIP * np.array([np.cos(p), np.sin(p), 0.0]))
    pe = om * T_TURN                              # 375°
    p_end = np.array([x0 + R_TURN * np.sin(pe), R_TURN * (1 - np.cos(pe)), 0.0])
    head = pe if case == 1 else 0.0               # Case 1: 15°,  Case 2: 0° 로 순간 변경
    d = np.array([np.cos(head), np.sin(head), 0.0])
    return p_end + U_SHIP * (t - T_TURN) * d, U_SHIP * d


# ----------------------------------------------------------------------
def make_mesh(ds: float = 1.0):
    # s = 0 이 꼬리(로프 끝), s = L 이 예인선
    return build_mesh([Segment(ROPE_DROGUE, L_ROPE, ds, label="rope drogue (30.5 m)"),
                       Segment(ARRAY, L_ARRAY, ds, label="horizontal array (273.9 m)"),
                       Segment(TOW_CABLE, L_TOW, ds, label="tow cable (723 m)")])


def steady_tow(mesh):
    """1) 정상 직진 예인의 정적 해 (예인선 고정 좌표계)."""
    model = c3.Cable3D(current=lambda x, y, z, t: (-U_SHIP + 0 * x, 0 * x, 0 * x))
    sol = BoxCableSolver(model, mesh)
    Y, info = sol.solve_static(c3.straight_tow_guess(mesh, U_SHIP), model.bc_free_end(),
                               model.bc_ship(lambda t: (0, 0, 0), lambda t: (0, 0, 0)))
    assert info.converged, "정상 예인 정적 해가 수렴하지 않음"
    return Y, info


def to_earth_frame(Y_static, t0, case):
    """2) 예인선 좌표계의 정적 해 → 지구 좌표계 초기조건."""
    Y = Y_static.copy()
    pos, vel = ship_state(t0, case)
    tv, nv, bv = c3.frame(Y[:, c3.PHI], Y[:, c3.TH])
    Y[:, c3.U], Y[:, c3.V], Y[:, c3.W] = tv @ vel, nv @ vel, bv @ vel   # 케이블도 배와 같이 움직임
    Y[:, c3.PX] += pos[0]
    Y[:, c3.PY] += pos[1]
    return Y


def run_case(case: int, scheme, dt: float, ds: float, t0: float = -T_STRAIGHT0):
    mesh = make_mesh(ds)
    Ys, _ = steady_tow(mesh)
    Y0 = to_earth_frame(Ys, t0, case)
    model = c3.Cable3D()                                  # 정지 해수 (해류 0)
    sol = BoxCableSolver(model, mesh, scheme=scheme)
    bcR = model.bc_ship(lambda t: ship_state(t, case)[0], lambda t: ship_state(t, case)[1])
    res = sol.simulate(Y0, t0, T_END, dt, model.bc_free_end(), bcR,
                       progress_every=100.0, label=f"Case {case}, {scheme.name}")
    s = mesh.s
    out = dict(
        t=res.t,
        depth_A=np.array([np.interp(S_POINT_A, s, c3.depth(Y)) for Y in res.Y]),
        T_ship=res.Y[:, -1, c3.T_],
        ship_xy=np.array([ship_state(t, case)[0][:2] for t in res.t]),
        end_xy=np.array([[np.interp(S_ARRAY_END, s, Y[:, c3.PX]),
                          np.interp(S_ARRAY_END, s, Y[:, c3.PY])] for Y in res.Y]),
        s=s, Y_last=res.Y[-1], Y_static=Ys,
        reductions=res.stats["reductions"], wall=res.stats["wall_time"],
    )
    return out


# ----------------------------------------------------------------------
def plot_all(R):
    os.makedirs(OUT, exist_ok=True)
    # ---------------- 그림 3: 궤적 ----------------
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    c1, c2 = R["case1_l05"], R["case2_l05"]
    ax.plot(*c1["ship_xy"].T, "k-", lw=1.6, label="Ship track (Case 1)")
    ax.plot(*c1["end_xy"].T, "k--", lw=1.2, label="Array end (Case 1)")
    ax.plot(*c2["ship_xy"].T, "k:", lw=1.4, label="Ship track (Case 2)")
    ax.plot(*c2["end_xy"].T, "k-.", lw=1.0, label="Array end (Case 2)")
    ax.set_aspect("equal")
    ax.set_xlim(0, 5000)
    ax.set_ylim(-1000, 2600)
    ax.set_xlabel("X-Travel Distance (m)")
    ax.set_ylabel("Y-Travel Distance (m)")
    ax.set_title("Fig. 3  Ship track and array end, 375° turn (R = 640 m)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig03_ship_track.png"), dpi=150)

    # ---------------- 그림 4: Point A 수심 ----------------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(c1["t"], -c1["depth_A"], "k-", lw=1.6, label="this code, λ∞ = -0.5 (Case 1)")
    if "case1_box" in R:
        b1 = R["case1_box"]
        ax.plot(b1["t"], -b1["depth_A"], "r--", lw=1.0, label="this code, Box method (Case 1)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.text(-180, 0.4, "Ship")
    ax.text(-180, -11.3, "Array")
    for tv in (0.0, T_TURN):
        ax.axvline(tv, color="k", lw=0.8)
    ax.text(-130, -1.6, "Straight\nRun", ha="center", fontsize=9)
    ax.text(0.5 * T_TURN, -1.6, "Circular Turn", ha="center", fontsize=9)
    ax.text(T_TURN + 150, -1.6, "Straight\nRun", ha="center", fontsize=9)
    ax.set_xlim(-200, 800)
    ax.set_ylim(-14, 2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Depth (m)")
    ax.set_title("Fig. 4  Depth of Point A (8.2 m aft of array head), U = 9.52 m/s")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig04_depth_pointA.png"), dpi=150)

    # ---------------- 그림 5: Case 2 예인점 장력 ----------------
    fig, axs = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True)
    for ax, key, lab in [(axs[0], "case2_box", "λ∞ = -1.0 (Box method)"),
                         (axs[1], "case2_l05", "λ∞ = -0.5")]:
        if key not in R:
            continue
        ax.plot(R[key]["t"], R[key]["T_ship"], "k-", lw=0.7)
        ax.set_ylim(6.5e4, 1.05e5)
        ax.set_xlim(-200, 800)
        ax.set_ylabel("Tension (N)")
        ax.text(500, 8.0e4, lab, fontsize=11)
        ax.grid(alpha=0.25)
    axs[1].set_xlabel("Time (s)")
    axs[0].set_title("Fig. 5  Tow cable tension at the ship, Case 2")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig05_tension_case2.png"), dpi=150)
    print("저장: results/fig03_ship_track.png, fig04_depth_pointA.png, fig05_tension_case2.png")


def summary(R):
    c1 = R["case1_l05"]
    t = c1["t"]
    print("\n[요약]  (논문 값은 그림에서 읽은 근사치)")
    print(f"  정상 예인 예인점 장력 : {c1['T_ship'][0]:9.0f} N   (논문 그림 5: ≈ 95,500 N)")
    print(f"  정상 예인 Point A 수심: {c1['depth_A'][0]:9.2f} m   (논문 그림 4: ≈ 12 m)")
    m = (t > 250) & (t < 430)
    print(f"  선회 중 Point A 수심  : {c1['depth_A'][m].mean():9.2f} m   (논문 그림 4: ≈ 3.6 m)")
    print(f"  선회 중 예인점 장력   : {c1['T_ship'][m].mean():9.0f} N   (논문 그림 5: ≈ 73,000 N)")
    if "case2_box" in R:
        for key in ("case2_box", "case2_l05"):
            r = R[key]
            mm = (r["t"] > T_TURN) & (r["t"] < T_TURN + 150)
            dT = np.abs(np.diff(r["T_ship"][mm]))
            print(f"  {key}: 순간 방향전환 후 150 s 동안 단계간 장력 변화 최대 {dT.max():8.0f} N,"
                  f" Δt 축소 {r['reductions']} 회, 계산시간 {r['wall']:.0f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=1.0, help="시간간격 [s]")
    ap.add_argument("--ds", type=float, default=1.0, help="절점 간격 [m]")
    ap.add_argument("--replot", action="store_true", help="저장된 결과로 그림만 다시 그림")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    store = os.path.join(OUT, "towed_array_results.npz")
    keys = [("case1_l05", 1, ga.LAMBDA_M05), ("case1_box", 1, ga.BOX),
            ("case2_l05", 2, ga.LAMBDA_M05), ("case2_box", 2, ga.BOX)]
    if args.replot and os.path.exists(store):
        raw = np.load(store, allow_pickle=True)
        R = {k: raw[k].item() for k in raw.files}
    else:
        print(describe(make_mesh(args.ds)))
        R = {}
        for key, case, scheme in keys:
            R[key] = run_case(case, scheme, args.dt, args.ds)
        np.savez(store, **{k: np.array(v, dtype=object) for k, v in R.items()})
    summary(R)
    plot_all(R)


if __name__ == "__main__":
    main()
