"""
그림 1 + 표 1 재현: 일반화-α 계열 알고리즘의 spectral radius ρ(ωΔt).

    python fig01_spectral_radius.py

결과: results/fig01_spectral_radius.png, 표 1 은 화면 출력.

읽는 법
  ρ = 1  : 그 주파수 성분이 매 시간단계마다 줄지 않는다 (수치감쇠 없음)
  ρ < 1  : 그 성분이 매 단계 ρ 배로 줄어든다 (수치감쇠)
  ωΔt 가 큰 쪽(오른쪽) = 시간간격으로 분해할 수 없는 '고주파' 성분.
  → Box method(λ∞=-1) 는 고주파 잡음을 전혀 줄이지 못한다(ρ≡1).
  → λ∞=-0.5 는 저주파(물리적 응답)는 거의 그대로(ρ≈1) 두고 고주파만 절반으로 줄인다.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import generalized_alpha as ga

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    os.makedirs(OUT, exist_ok=True)

    # ---------------- 표 1 ----------------
    print("표 1. 일반화-α 로 구현되는 알고리즘 (식 29 로 계산)")
    print(f"  {'Algorithm':22s} {'αm':>7s} {'αk':>7s} {'γ':>7s}   2차정확도(식 27)")
    for p in ga.TABLE1:
        print(f"  {p.name:22s} {p.alpha_m:7.3f} {p.alpha_k:7.3f} {p.gamma:7.3f}   {p.second_order}")
    print("  ※ 논문 표 1 의 λ∞=0.0 행은 αm, αk 가 서로 바뀌어 있고, λ∞=+0.75 행의 αk 는 부호가 틀림.")

    # ---------------- 그림 1 ----------------
    w = np.logspace(-3, 3, 600)
    styles = {
        "Box method": dict(color="k", lw=1.4, marker="s", markevery=60, ms=4, mfc="w"),
        "Trapezoidal rule": dict(color="k", ls="--", lw=1.2),
        "Backward differences": dict(color="k", ls=":", lw=1.4),
        "λ∞ = +0.00": dict(color="k", ls="-.", lw=1.0),
        "λ∞ = -0.50": dict(color="k", lw=1.0),
        "λ∞ = +0.75": dict(color="k", lw=1.0, marker="+", markevery=50, ms=7),
    }
    labels = {"λ∞ = +0.00": "λ∞ = 0.0", "λ∞ = -0.50": "λ∞ = -0.5", "λ∞ = +0.75": "λ∞ = +0.75"}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for p in ga.TABLE1:
        rho = ga.spectral_radius(p, w)
        ax.semilogx(w, rho, label=labels.get(p.name, p.name), **styles[p.name])
    # 식 (28) 과 증폭행렬 고유값이 일치하는지 몇 점에서 확인
    chk = np.logspace(-3, 3, 13)
    for p in ga.TABLE1:
        assert np.allclose(ga.spectral_radius(p, chk), ga.spectral_radius_numeric(p, chk))
    ax.set_xlim(1e-3, 1e3)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\omega\,\Delta t$")
    ax.set_ylabel(r"Spectral radius ($\rho$)")
    ax.set_title("Fig. 1  Spectral radii of the generalized-α family (Eq. 28)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    path = os.path.join(OUT, "fig01_spectral_radius.png")
    fig.savefig(path, dpi=150)
    print("저장:", path)


if __name__ == "__main__":
    main()
