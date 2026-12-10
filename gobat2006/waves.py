"""
waves.py
========
그림 6·7 (심해 계류) 의 동적 하중: 불규칙파.

논문 7.2절: 유의파고 Hs = 9.8 m, 첨두주기 Tp = 16 s 의 해상 상태 (Monterey Bay 25년 빈도 폭풍).
논문은 스펙트럼 형태를 밝히지 않았으므로, 해양공학에서 흔히 쓰는 Bretschneider
(2-모수 Pierson-Moskowitz) 스펙트럼을 가정한다.

    S(ω) = (5/16) Hs² ωp⁴ / ω⁵ · exp[-(5/4)(ωp/ω)⁴],   ωp = 2π/Tp

성분파 n 개를 겹친 선형 심해파 (선형 Airy 이론, 수심 1860 m ≫ 파장 → 심해파):
    η(x,t) = Σ a_i cos(k_i x - ω_i t + ε_i),      a_i = √(2 S(ω_i) Δω),  k_i = ω_i²/g
    수평유속 u =  Σ a_i ω_i e^{-k_i d} cos(k_i x - ω_i t + ε_i)
    연직유속 w =  Σ a_i ω_i e^{-k_i d} sin(k_i x - ω_i t + ε_i)     (위쪽 +)
  d = 평균 수면 아래 깊이.  ε_i 는 난수 위상 (seed 고정 → 같은 파랑 재현).

시작 순간의 충격을 피하려고 처음 ramp 초 동안 진폭을 0 → 1 로 부드럽게 키운다
(논문에는 언급이 없는 가정).
"""

import numpy as np

from materials import GRAV


def bretschneider(omega, Hs, Tp):
    """Bretschneider 스펙트럼 S(ω) [m² s]."""
    wp = 2.0 * np.pi / Tp
    return 5.0 / 16.0 * Hs ** 2 * wp ** 4 / omega ** 5 * np.exp(-1.25 * (wp / omega) ** 4)


class RandomWave:
    def __init__(self, Hs=9.8, Tp=16.0, n=120, w_lo=0.5, w_hi=3.5, seed=2006, ramp=30.0):
        wp = 2.0 * np.pi / Tp
        rng = np.random.default_rng(seed)
        edges = np.linspace(w_lo * wp, w_hi * wp, n + 1)
        dw = np.diff(edges)
        # 성분 주파수를 칸 안에서 조금씩 흔들어 둔다 (신호가 짧은 주기로 반복되지 않게)
        self.omega = edges[:-1] + dw * rng.uniform(0.25, 0.75, n)
        self.amp = np.sqrt(2.0 * bretschneider(self.omega, Hs, Tp) * dw)
        self.k = self.omega ** 2 / GRAV
        self.eps = rng.uniform(0.0, 2.0 * np.pi, n)
        self.ramp = ramp
        self.Hs, self.Tp = Hs, Tp

    @property
    def Hs_check(self):
        """이산화한 스펙트럼의 유의파고 4√m0 (Hs 와 거의 같아야 함)."""
        return 4.0 * np.sqrt(np.sum(0.5 * self.amp ** 2))

    def _r(self, t):
        """시작 램프 r(t) 와 그 시간미분."""
        if t >= self.ramp:
            return 1.0, 0.0
        a = np.pi / self.ramp
        return 0.5 * (1 - np.cos(a * t)), 0.5 * a * np.sin(a * t)

    def elevation(self, x, t):
        r, _ = self._r(t)
        return r * np.sum(self.amp * np.cos(self.k * x - self.omega * t + self.eps))

    def elevation_rate(self, x, t):
        """dη/dt — 파도를 따라 움직이는 부이의 연직속도."""
        r, dr = self._r(t)
        ph = self.k * x - self.omega * t + self.eps
        eta = np.sum(self.amp * np.cos(ph))
        deta = np.sum(self.amp * self.omega * np.sin(ph))
        return r * deta + dr * eta

    def velocity(self, x, depth, t):
        """물입자 속도 (수평, 연직).  x, depth 는 같은 모양의 배열."""
        r, _ = self._r(t)
        x = np.asarray(x, float)[..., None]
        d = np.maximum(np.asarray(depth, float), 0.0)[..., None]
        ph = self.k * x - self.omega * t + self.eps
        c = self.amp * self.omega * np.exp(-self.k * d)
        return r * np.sum(c * np.cos(ph), axis=-1), r * np.sum(c * np.sin(ph), axis=-1)
