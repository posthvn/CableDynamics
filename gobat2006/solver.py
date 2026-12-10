"""
solver.py
=========
논문 3장(공간 이산화), 4장(시간 적분), 6장(비선형 솔버) 을 구현한 범용 솔버.
2D 모델(cable2d.Cable2D) 과 3D 모델(cable3d.Cable3D) 이 같은 솔버를 쓴다.

모델은 다음을 제공하면 된다:
    N                         : 절점 당 변수 개수
    M(Yb, P, t)  -> (ns,N,N)  : ∂Y/∂t 계수 행렬
    K(Yb, P)     -> (ns,N,N)  : ∂Y/∂s 계수 행렬
    F(Y, P, t, static, Y_bottom=None) -> (ns,N) : 나머지 항
    error_scale(Y, mesh) -> (n,N)               : 식 (39) 의 χ

------------------------------------------------------------------------
[1] 공간 이산화 (3장, 식 11)   — "Box method 의 공간 부분"
    절점 j-1, j 사이의 반-격자점(j-1/2) 에서 방정식을 세운다.

      M(Ȳ)·(Ẏ_{j-1}+Ẏ_j)/2 + K(Ȳ)·(Y_j-Y_{j-1})/Δs_j + (F_{j-1}+F_j)/2 = 0
      Ȳ = (Y_{j-1}+Y_j)/2

    절점 n 개 → 반-격자점 방정식 N(n-1) 개 + 경계조건 N 개 = 미지수 N·n 개.
    (식 13 이 보여주듯 F 는 절점값의 평균을 쓴다.)

[2] 시간 적분: 일반화-α (4장, 식 25, 26, 30~32)
      (1-αm) M^αm Ẏ^i + αm M^αm Ẏ^{i-1}
    + (1-αk) K^αk Y'^i + αk K^αk Y'^{i-1} + (1-αk) F^i + αk F^{i-1} = 0     (30)
      M^αm = (1-αm)M^i + αm M^{i-1},   K^αk = (1-αk)K^i + αk K^{i-1}         (31,32)
      Y^i  = Y^{i-1} + Δt[(1-γ)Ẏ^{i-1} + γẎ^i]                             (26)
    (식 25, 30 에 보이는 "+K̃Y" 항은 식 25 의 전개와 맞지 않는 인쇄 오류로 보고 뺐다.)

[3] 비선형 솔버 (6장, 식 37~41): 뉴턴 반복 + 적응 이완(adaptive relaxation)
      Y^{k+1} = Y^k + μ ΔY^k                                                (38)
      σ^k = 1/(Nn) Σ_m (1/χ_m) Σ_j |ΔY^k_{j,m}|                            (39)
      σ^{k+1} > σ^k → μ^{k+1} = μ^k / R1   (R1 = 1.1)                       (40)
      σ^{k+1} < σ^k → μ^{k+1} = R2 μ^k     (R2 = 1.02, 단 μ ≤ μ0)            (41)
      μ ≥ μ0/1000
    ΔY^k 는 자코비안 J ΔY = -R 을 풀어서 얻는다 (Numerical Recipes 의
    'relaxation method' 와 같다).  자코비안은 반-격자점 방정식이 양 끝 절점
    2개에만 의존한다는 점을 이용해 블록 단위 수치미분으로 만들고,
    띠행렬(banded) 풀이(scipy.linalg.solve_banded) 로 O(n) 에 푼다.

[4] 적응 시간간격 (4.3절)
    어떤 시간 단계에서 뉴턴 반복이 수렴하지 않으면 Δt 를 1/10 로 줄여
    10 단계를 진행한다.  이것을 재귀적으로 최대 4번(Δt/10^4) 까지 허용한다.
    출력은 항상 원래 Δt 간격으로 나온다.
------------------------------------------------------------------------
"""

from dataclasses import dataclass, field
import time

import numpy as np
from scipy.linalg import solve_banded

from generalized_alpha import GenAlpha, LAMBDA_M05


@dataclass
class NewtonInfo:
    converged: bool
    iterations: int
    sigma: list = field(default_factory=list)   # 반복별 오차 σ^k (식 39)
    mu: list = field(default_factory=list)      # 반복별 이완계수 μ^k


@dataclass
class SimResult:
    t: np.ndarray            # 출력 시각 (nt,)
    Y: np.ndarray            # 절점 변수 이력 (nt, n, N)
    stats: dict
    failed_at: float | None = None


class BoxCableSolver:
    """논문 3·4·6장의 수치기법을 담은 솔버."""

    R1 = 1.1      # 식 (40)
    R2 = 1.02     # 식 (41)

    def __init__(self, model, mesh, scheme: GenAlpha = LAMBDA_M05,
                 tol: float = 1e-6, max_iter: int = 30, mu0_dynamic: float = 1.0,
                 max_level: int = 4, diverge_sigma: float = 1e3):
        self.model = model
        self.mesh = mesh
        self.P = mesh.props
        self.ds = np.diff(mesh.s)[:, None]       # (n-1, 1)
        self.n = mesh.n_nodes
        self.N = model.N
        self.scheme = scheme
        self.tol = tol
        self.max_iter = max_iter
        self.mu0_dynamic = mu0_dynamic
        self.max_level = max_level               # 적응 Δt 최대 단계 (4 → Δt/10^4)
        self.diverge_sigma = diverge_sigma
        self.stats = dict(steps=0, newton_iters=0, reductions=0, max_level_used=0)

    # ==================================================================
    # [1] 반-격자점 방정식 (정적 / 동적)
    # ==================================================================
    def _seg_static(self, YL, YR, t, YbotL=None, YbotR=None):
        """정적: K(Ȳ)·(Y_j - Y_{j-1})/Δs + (F_{j-1} + F_j)/2."""
        P, mdl = self.P, self.model
        K = mdl.K(0.5 * (YL + YR), P)
        F = 0.5 * (mdl.F(YL, P, t, True, YbotL) + mdl.F(YR, P, t, True, YbotR))
        return np.einsum("sij,sj->si", K, (YR - YL) / self.ds) + F

    def _seg_dynamic(self, YL, YR, c, YbotL=None, YbotR=None):
        """동적: 식 (30). c 에는 이전 시간(i-1) 값들이 들어 있다."""
        P, mdl, sch = self.P, self.model, self.scheme
        am, ak = sch.alpha_m, sch.alpha_k
        YdL = sch.ydot_new(YL, c["YL0"], c["YdL0"], c["dt"])        # 식 (26)
        YdR = sch.ydot_new(YR, c["YR0"], c["YdR0"], c["dt"])
        Yb = 0.5 * (YL + YR)
        Ma = (1 - am) * mdl.M(Yb, P, c["t1"]) + am * c["M0"]          # 식 (31)
        Ka = (1 - ak) * mdl.K(Yb, P) + ak * c["K0"]                    # 식 (32)
        Ydot = 0.5 * ((1 - am) * (YdL + YdR) + am * (c["YdL0"] + c["YdR0"]))
        dYds = ((1 - ak) * (YR - YL) + ak * (c["YR0"] - c["YL0"])) / self.ds
        F = (0.5 * (1 - ak) * (mdl.F(YL, P, c["t1"], False, YbotL)
                               + mdl.F(YR, P, c["t1"], False, YbotR))
             + ak * c["Fb0"])
        return (np.einsum("sij,sj->si", Ma, Ydot)
                + np.einsum("sij,sj->si", Ka, dYds) + F)

    # ==================================================================
    # [3] 뉴턴 반복 + 적응 이완
    # ==================================================================
    def _fd_steps(self, Y, scale):
        """수치미분 간격 h = √ε_machine · max(|Y|, χ)."""
        return 1.5e-8 * np.maximum(np.abs(Y), scale)

    def _jacobian(self, seg, Y, Rseg, rL, rR, bcL, bcR, t, h):
        """블록 자코비안.  반-격자점 j-1/2 방정식은 절점 j-1, j 에만 의존하므로
        각 변수 m 을 '모든 왼쪽 절점' 에서 한꺼번에 흔들어도 서로 섞이지 않는다."""
        YL, YR = Y[:-1], Y[1:]
        hL, hR = h[:-1], h[1:]
        N = self.N
        JL = np.empty((self.n - 1, N, N))
        JR = np.empty((self.n - 1, N, N))
        for m in range(N):
            Yp = YL.copy()
            Yp[:, m] += hL[:, m]
            JL[:, :, m] = (seg(Yp, YR) - Rseg) / hL[:, m, None]
            Yp = YR.copy()
            Yp[:, m] += hR[:, m]
            JR[:, :, m] = (seg(YL, Yp) - Rseg) / hR[:, m, None]
        JbL = np.empty((len(rL), N))
        JbR = np.empty((len(rR), N))
        for m in range(N):
            y = Y[0].copy()
            y[m] += h[0, m]
            JbL[:, m] = (bcL(y, t) - rL) / h[0, m]
            y = Y[-1].copy()
            y[m] += h[-1, m]
            JbR[:, m] = (bcR(y, t) - rR) / h[-1, m]
        return JbL, JL, JR, JbR

    def _solve_linear(self, JbL, JL, JR, JbR, rhs):
        """블록 띠행렬 J ΔY = rhs 를 푼다 (행 스케일링 + LAPACK 띠행렬 LU).

        행 순서 : [왼쪽 경계조건 nL | 반-격자점 1..n-1 (각 N) | 오른쪽 경계조건 nR]
        열 순서 : 절점 0 의 N 개 변수, 절점 1 의 N 개 변수, ...
        """
        n, N = self.n, self.N
        nL, nR = JbL.shape[0], JbR.shape[0]
        assert nL + nR == N, "경계조건 개수의 합은 N 이어야 한다"
        ntot = n * N
        lo, up = N + nL - 1, N + nR - 1                 # 아래/위 띠 폭
        tiny = 1e-300
        sL = 1.0 / np.maximum(np.abs(JbL).max(axis=1), tiny)
        sS = 1.0 / np.maximum(np.maximum(np.abs(JL).max(axis=2), np.abs(JR).max(axis=2)), tiny)
        sR = 1.0 / np.maximum(np.abs(JbR).max(axis=1), tiny)
        ab = np.zeros((lo + up + 1, ntot))               # ab[up + i - j, j] = J[i, j]
        for r in range(nL):
            for m in range(N):
                ab[up + r - m, m] = JbL[r, m] * sL[r]
        cols = np.arange(n - 1) * N
        for q in range(N):
            for m in range(N):
                ab[up + nL + q - m, cols + m] = JL[:, q, m] * sS[:, q]
                ab[up + nL + q - m - N, cols + N + m] = JR[:, q, m] * sS[:, q]
        r0, c0 = ntot - nR, (n - 1) * N
        for p in range(nR):
            for m in range(N):
                ab[up + (r0 + p) - (c0 + m), c0 + m] = JbR[p, m] * sR[p]
        b = rhs * np.concatenate([sL, sS.ravel(), sR])
        return solve_banded((lo, up), ab, b, overwrite_ab=True,
                            overwrite_b=True, check_finite=False)

    def newton(self, Y0, seg, bcL, bcR, t, mu0=1.0, tol=None, max_iter=None,
               lag_bottom=False, adaptive=True, verbose=False):
        """식 (37)~(41) 의 비선형 반복.

        lag_bottom=True : 해저면 힘을 '현재 반복값 위치' 로 고정해서 자코비안에서
                          뺀다 (논문처럼 위치를 별도로 적분하는 방식과 같은 효과).
        adaptive=False  : 이완계수를 μ0 로 고정 (그림 2 의 점선 비교용).
        """
        tol = self.tol if tol is None else tol
        max_iter = self.max_iter if max_iter is None else max_iter
        Y = Y0.copy()
        info = NewtonInfo(False, 0)
        mu, sig_prev = mu0, np.inf
        for k in range(max_iter):
            if lag_bottom:      # 해저면 힘 계산용 위치를 이번 반복값으로 고정
                Yb0, Yb1 = Y[:-1].copy(), Y[1:].copy()
                f = lambda a, b: seg(a, b, Yb0, Yb1)
            else:
                f = seg
            Rseg = f(Y[:-1], Y[1:])
            rL, rR = bcL(Y[0], t), bcR(Y[-1], t)
            R = np.concatenate([rL, Rseg.ravel(), rR])
            if not np.all(np.isfinite(R)):
                break
            scale = self.model.error_scale(Y, self.mesh)
            h = self._fd_steps(Y, scale)
            J = self._jacobian(f, Y, Rseg, rL, rR, bcL, bcR, t, h)
            try:
                dY = self._solve_linear(*J, -R).reshape(self.n, self.N)
            except (np.linalg.LinAlgError, ValueError):
                break
            sig = float(np.mean(np.abs(dY) / scale))               # 식 (39)
            if not np.isfinite(sig):
                break
            if k > 0 and adaptive:
                if sig > sig_prev:
                    mu = max(mu / self.R1, mu0 / 1000.0)          # 식 (40)
                else:
                    mu = min(mu * self.R2, mu0)                   # 식 (41)
            Y = Y + mu * dY                                       # 식 (38)
            info.sigma.append(sig)
            info.mu.append(mu)
            info.iterations = k + 1
            if verbose:
                print(f"    iter {k + 1:4d}  σ = {sig:.3e}  μ = {mu:.4f}")
            if sig < tol:
                info.converged = True
                break
            if sig > self.diverge_sigma:
                break
            sig_prev = sig
        return Y, info

    # ==================================================================
    # 정적 해석
    # ==================================================================
    def solve_static(self, Y_guess, bcL, bcR, t=0.0, mu0=1.0, tol=None,
                     max_iter=500, lag_bottom=False, adaptive=True, verbose=False):
        """정적 평형 형상을 구한다 (시간미분항 = 0)."""
        seg = lambda YL, YR, a=None, b=None: self._seg_static(YL, YR, t, a, b)
        return self.newton(Y_guess, seg, bcL, bcR, t, mu0=mu0, tol=tol,
                           max_iter=max_iter, lag_bottom=lag_bottom,
                           adaptive=adaptive, verbose=verbose)

    # ==================================================================
    # [2] 한 시간 단계 Δt 전진
    # ==================================================================
    def step(self, Y0, Yd0, t0, dt, bcL, bcR):
        P, mdl = self.P, self.model
        t1 = t0 + dt
        YL0, YR0 = Y0[:-1], Y0[1:]
        Yb0 = 0.5 * (YL0 + YR0)
        ctx = dict(dt=dt, t1=t1, YL0=YL0, YR0=YR0, YdL0=Yd0[:-1], YdR0=Yd0[1:],
                   M0=mdl.M(Yb0, P, t0), K0=mdl.K(Yb0, P),
                   Fb0=0.5 * (mdl.F(YL0, P, t0, False) + mdl.F(YR0, P, t0, False)))
        seg = lambda YL, YR, a=None, b=None: self._seg_dynamic(YL, YR, ctx, a, b)
        Y1, info = self.newton(Y0, seg, bcL, bcR, t1, mu0=self.mu0_dynamic)
        self.stats["newton_iters"] += info.iterations
        if not info.converged:
            return None
        Yd1 = self.scheme.ydot_new(Y1, Y0, Yd0, dt)                # 식 (26)
        return Y1, Yd1

    # ==================================================================
    # [4] 적응 시간간격
    # ==================================================================
    def _advance(self, Y, Yd, t, dt, bcL, bcR, level):
        out = self.step(Y, Yd, t, dt, bcL, bcR)
        if out is not None:
            self.stats["steps"] += 1
            return True, out[0], out[1]
        if level >= self.max_level:
            return False, Y, Yd
        self.stats["reductions"] += 1
        self.stats["max_level_used"] = max(self.stats["max_level_used"], level + 1)
        sub = dt / 10.0
        for k in range(10):                    # Δt/10 로 10 번
            ok, Y, Yd = self._advance(Y, Yd, t + k * sub, sub, bcL, bcR, level + 1)
            if not ok:
                return False, Y, Yd
        return True, Y, Yd

    def simulate(self, Y0, t0, t_end, dt, bcL, bcR, Yd0=None,
                 progress_every: float | None = None, label: str = ""):
        """t0 → t_end 동적 해석.  Y0 는 보통 정적 해(Ẏ0 = 0)."""
        nsteps = int(round((t_end - t0) / dt))
        Y = Y0.copy()
        Yd = np.zeros_like(Y0) if Yd0 is None else Yd0.copy()
        ts, Ys = [t0], [Y.copy()]
        failed = None
        wall = time.time()
        next_report = t0 + (progress_every or np.inf)
        for i in range(nsteps):
            t = t0 + i * dt
            ok, Y, Yd = self._advance(Y, Yd, t, dt, bcL, bcR, 0)
            if not ok:
                failed = t
                print(f"  [{label}] t = {t:.3f} s 에서 Δt/10^{self.max_level} 로도 수렴 실패 → 중단")
                break
            ts.append(t + dt)
            Ys.append(Y.copy())
            if t + dt >= next_report - 1e-9:
                print(f"  [{label}] t = {t + dt:8.2f} s   (경과 {time.time() - wall:6.1f} s,"
                      f" Δt 축소 {self.stats['reductions']} 회)")
                next_report += progress_every
        stats = dict(self.stats, wall_time=time.time() - wall)
        return SimResult(np.array(ts), np.array(Ys), stats, failed)
