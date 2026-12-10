"""
generalized_alpha.py
====================
논문 4.1절 "Generalized-α method" 의 계수와 수치 안정성(spectral radius) 계산.

Gobat & Grosenbaugh (2006), Ocean Engineering 33, 1373-1400.

[식 ↔ 코드 대응표]
  식 (26) Y^i = Y^{i-1} + Δt[(1-γ)Ẏ^{i-1} + γẎ^i]  →  GenAlpha.ydot_new()
  식 (27) 2차 정확도 조건  αm - αk + γ = 1/2       →  GenAlpha.second_order
  식 (28) spectral radius ρ(ωΔt)                  →  spectral_radius()
  식 (29) λ∞ → (αk, αm, γ)                         →  GenAlpha.from_lambda_inf()
  표 1    대표 알고리즘 계수                        →  TABLE1

[핵심 아이디어]
  공간 이산화 후 케이블 방정식은  M·Ẏ + K·Y + F = 0  (식 12) 형태의 1계 상미분방정식.
  일반화-α 방법은 "관성항(M·Ẏ)" 은 αm 으로, "강성/하중항(K·Y, F)" 은 αk 로
  이전 시간 i-1 과 현재 시간 i 사이를 가중평균해서 방정식을 만족시킨다 (식 25).

      (1-αm) M Ẏ^i + αm M Ẏ^{i-1} + (1-αk) K Y^i + αk K Y^{i-1}
                                   + (1-αk) F^i + αk F^{i-1} = 0     ... (25)

  세 매개변수 (αm, αk, γ) 를 바꾸면 Box method, 사다리꼴 공식, 후방차분 등
  기존의 여러 방법을 모두 하나의 틀로 표현할 수 있다 (표 1).

[논문 표 1 의 오타 두 곳 — 식 (29) 와 식 (27) 로 확인]
  * λ∞ = 0.0  행:  논문은 (αm, αk) = (0.0, -0.5) 로 적었지만
                   식 (29) 에 넣으면 (αm, αk) = (-0.5, 0.0) 이다.
                   논문 값으로는 αm-αk+γ = 1.5 ≠ 0.5 가 되어 2차 정확도 조건(27)도 깨진다.
  * λ∞ = +0.75 행: 논문은 αk = 3.0 이지만 식 (29) 로는 αk = -3.0 이다.
                   (αm-αk+γ = -6.5+3.0+4.0 = 0.5 ✓)
  아래 TABLE1 은 식 (29) 로 계산한 "올바른" 값을 쓴다.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GenAlpha:
    """일반화-α 시간적분의 세 매개변수 묶음."""

    alpha_m: float
    alpha_k: float
    gamma: float
    name: str = ""

    # ------------------------------------------------------------------
    # 생성 함수
    # ------------------------------------------------------------------
    @classmethod
    def from_lambda_inf(cls, lam_inf: float, name: str | None = None) -> "GenAlpha":
        """식 (29): 무한 주파수에서의 고유값 λ∞ 하나로 세 계수를 결정.

            αk = λ∞/(λ∞-1),   αm = (3λ∞+1)/(2λ∞-2),   γ = -1/(λ∞-1)

        λ∞ = -1 이면 Box method (수치감쇠 없음),
        λ∞ 가 0 에 가까울수록 고주파 수치감쇠가 커진다.
        논문 권장값(WHOI Cable 기본값) 은 λ∞ = -0.5.
        """
        lam = float(lam_inf)
        a_k = lam / (lam - 1.0) + 0.0      # (+0.0: -0.0 표기 방지)
        a_m = (3.0 * lam + 1.0) / (2.0 * lam - 2.0)
        gam = -1.0 / (lam - 1.0)
        return cls(a_m, a_k, gam, name or f"λ∞ = {lam:+.2f}")

    # ------------------------------------------------------------------
    # 성질
    # ------------------------------------------------------------------
    @property
    def second_order(self) -> bool:
        """식 (27): αm - αk + γ = 1/2 이면 시간 2차 정확도."""
        return abs(self.alpha_m - self.alpha_k + self.gamma - 0.5) < 1e-12

    def ydot_new(self, Y_new, Y_old, Ydot_old, dt):
        """식 (26) 을 Ẏ^i 에 대해 푼 것.

            Y^i = Y^{i-1} + Δt[(1-γ)Ẏ^{i-1} + γẎ^i]
         →  Ẏ^i = (Y^i - Y^{i-1})/(γΔt) - (1-γ)/γ · Ẏ^{i-1}
        """
        g = self.gamma
        return (Y_new - Y_old) / (g * dt) - (1.0 - g) / g * Ydot_old

    def __str__(self) -> str:  # 보기 좋게 출력
        return (f"{self.name:22s} αm={self.alpha_m:+.3f}  αk={self.alpha_k:+.3f}"
                f"  γ={self.gamma:+.3f}  (2차정확도: {self.second_order})")


# ----------------------------------------------------------------------
# 표 1: 대표적인 알고리즘
# ----------------------------------------------------------------------
BOX = GenAlpha(0.5, 0.5, 0.5, "Box method")              # = λ∞ = -1
TRAPEZOIDAL = GenAlpha(0.0, 0.0, 0.5, "Trapezoidal rule")
BACKWARD_DIFF = GenAlpha(0.0, 0.0, 1.0, "Backward differences")
LAMBDA_0 = GenAlpha.from_lambda_inf(0.0)
LAMBDA_M05 = GenAlpha.from_lambda_inf(-0.5)               # WHOI Cable 기본값
LAMBDA_P075 = GenAlpha.from_lambda_inf(+0.75)

TABLE1 = [BOX, TRAPEZOIDAL, BACKWARD_DIFF, LAMBDA_0, LAMBDA_M05, LAMBDA_P075]


# ----------------------------------------------------------------------
# 안정성 해석
# ----------------------------------------------------------------------
def spectral_radius(p: GenAlpha, omega_dt) -> np.ndarray:
    """식 (28): 증폭행렬 고유값 λ1,2 의 최대 절댓값 ρ.

    모델 문제는 1계 방정식  ẏ + ω y = 0  (ω>0) 이다.
    일반화-α 는 (y, Ẏ) 두 개를 상태로 가지므로 증폭행렬이 2x2 이고
    고유값이 2개 (λ1, λ2) 나온다.
    """
    am, ak, g = p.alpha_m, p.alpha_k, p.gamma
    h = np.asarray(omega_dt, dtype=complex)          # 음수 판별식 대비 복소수 sqrt
    denom = 2.0 * (g * h * (ak - 1.0) + am - 1.0)
    b = 2.0 * am - 1.0 + (1.0 - g - ak + 2.0 * g * ak) * h
    disc = (h ** 2 * ((g - 1.0) ** 2 + ak * (ak + 2.0 * g - 2.0))
            + 2.0 * h * (g + 2.0 * am - ak - 1.0) + 1.0)
    lam1 = (b + np.sqrt(disc)) / denom
    lam2 = (b - np.sqrt(disc)) / denom
    return np.maximum(np.abs(lam1), np.abs(lam2))


def spectral_radius_numeric(p: GenAlpha, omega_dt) -> np.ndarray:
    """식 (28) 검증용: 증폭행렬을 직접 만들어 고유값을 수치적으로 구한다.

    ẏ + ωy = 0 에 식 (25), (26) 을 적용하고 z = ΔtẎ 로 두면 (h = ωΔt)

        (1-αm) z^i + αm z^{i-1} + h[(1-αk) y^i + αk y^{i-1}] = 0
        y^i - γ z^i = y^{i-1} + (1-γ) z^{i-1}

    즉  A·[y, z]^i = B·[y, z]^{i-1},  증폭행렬 G = A^{-1} B.
    """
    am, ak, g = p.alpha_m, p.alpha_k, p.gamma
    out = []
    for h in np.atleast_1d(omega_dt):
        A = np.array([[h * (1 - ak), 1 - am], [1.0, -g]])
        B = np.array([[-h * ak, -am], [1.0, 1 - g]])
        G = np.linalg.solve(A, B)
        out.append(np.max(np.abs(np.linalg.eigvals(G))))
    return np.array(out)


if __name__ == "__main__":
    print("표 1 (식 29 로 계산한 값)")
    for p in TABLE1:
        print("  ", p)
    w = np.logspace(-3, 3, 7)
    print("\nρ(ωΔt), 식 (28) vs 수치 고유값:")
    for p in TABLE1:
        print(f"  {p.name:22s}", np.round(spectral_radius(p, w), 4),
              np.allclose(spectral_radius(p, w), spectral_radius_numeric(p, w)))
