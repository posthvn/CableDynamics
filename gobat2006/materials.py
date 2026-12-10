"""
materials.py
============
논문 부록(Appendix A) 의 케이블·부품 물성치, 그리고 케이블을 절점(node)으로
나누는 메쉬 생성 함수.

[용어]
  segment(구간) : 같은 재료로 된 케이블 한 토막 (예: 723 m 예인 케이블)
  element(요소) : 인접한 두 절점 사이 (논문의 반-격자점 j-1/2 에 해당)
  node(절점)    : 미지수 Y 가 정의되는 점.  절점 n 개 → 요소 n-1 개

[좌표 s]
  s 는 "늘어나기 전(unstretched)" 케이블을 따라 잰 길이 (Lagrangian 좌표).
  계류선(mooring)은 s=0 이 앵커, s=L 이 해면 부이.
  예인 케이블은 s=0 이 꼬리(자유단), s=L 이 예인선.
"""

from dataclasses import dataclass, field

import numpy as np

RHO_W = 1025.0   # 해수 밀도 [kg/m^3]
GRAV = 9.81      # 중력가속도 [m/s^2]


@dataclass(frozen=True)
class Material:
    """케이블 재료 (단위길이 당 물성치)."""

    name: str
    EA: float          # 축강성 [N]
    EI: float          # 굽힘강성 [N m^2]
    GJ: float          # 비틀림강성 [N m^2] (2D 모델에서는 쓰지 않음, 기록용)
    mass: float        # 질량 [kg/m]
    added_mass: float  # 부가질량 [kg/m]
    wet_weight: float  # 수중중량 [N/m]  (양수: 가라앉음, 음수: 뜸)
    diameter: float    # 직경 [m]
    Cdn: float         # 법선(수직) 항력계수
    Cdt: float         # 접선 항력계수


@dataclass(frozen=True)
class CableFloat:
    """케이블에 붙이는 부력재(플로트) 1개의 물성 (부록 A.2 표)."""

    name: str
    d_eq: float        # 등가직경 [m] (같은 투영면적을 갖는 구의 직경)
    mass: float        # [kg]
    added_mass: float  # [kg]
    wet_weight: float  # [N] (음수 = 부력)
    Cdn: float
    Cdt: float


# ----------------------------------------------------------------------
# A.1 예인 수평 배열 (towed horizontal array)
# ----------------------------------------------------------------------
TOW_CABLE = Material("1.6-inch tow cable", 1e8, 1000.0, 50.0, 2.37, 1.33, 2.33, 0.041, 2.0, 0.015)
ARRAY = Material("3.125-inch array", 1e8, 1000.0, 50.0, 5.07, 5.07, 0.0, 0.079, 1.8, 0.009)
ROPE_DROGUE = Material("1-inch rope drogue", 5e6, 0.01, 0.01, 0.58, 0.52, 0.57, 0.025, 1.8, 0.022)

# ----------------------------------------------------------------------
# A.2 심해 해양관측 계류선 (deepwater S-tether mooring)
# ----------------------------------------------------------------------
VECTRAN_EOM = Material("Vectran EOM cable", 5e6, 0.14, 0.1, 0.47, 0.34, 1.49, 0.0206, 2.0, 0.01)
ARMORED_EOM = Material("Armored EOM cable", 1e7, 0.5, 0.3, 0.85, 0.55, 2.98, 0.0262, 1.5, 0.01)
SNUBBER = Material("Snubber hose", 3e4, 1000.0, 500.0, 17.0, 14.33, 21.96, 0.1334, 1.5, 0.01)
MEDIUM_FLOAT = CableFloat("medium cable float", 0.45, 18.5, 14.8, -110.8, 1.0, 0.2)
LARGE_FLOAT = CableFloat("large cable float", 0.58, 37.9, 31.8, -214.8, 1.0, 0.2)

# ----------------------------------------------------------------------
# A.3 천해 체인 계류선 (all-chain shallow-water mooring)
# ----------------------------------------------------------------------
TRAWLER_CHAIN = Material("1/2-inch trawler chain", 6.44e7, 10.0, 0.1, 3.73, 0.48, 31.85, 0.0495, 0.5, 0.05)
AXPACK = Material("AxPack", 8.0e7, 3.0e4, 0.1, 10.02, 4.67, 70.82, 0.0762, 0.8, 0.065)


@dataclass
class Segment:
    """케이블 구간 하나.

    floats : ((CableFloat, 개수), ...) — 플로트를 구간 전체에 고르게 '펴 바른다'(smear).
             (논문 2D 이산화는 절점 사이에 점하중을 둘 수 없으므로,
              WHOI Cable 처럼 단위길이 물성에 더해 주는 방식을 쓴다.)
    """

    material: Material
    length: float
    ds: float = 1.0                 # 원하는 절점 간격 [m]
    n_elem: int | None = None       # 요소 수를 직접 줄 때 (ds 보다 우선)
    floats: tuple = ()
    label: str = ""

    def n_elements(self) -> int:
        if self.n_elem is not None:
            return int(self.n_elem)
        return max(1, int(round(self.length / self.ds)))


@dataclass
class Mesh:
    """절점 좌표와 요소별 물성 배열."""

    s: np.ndarray                    # 절점의 s 좌표 (n,)
    props: dict                      # 요소별 물성 {이름: (n-1,) 배열}
    seg_of_elem: np.ndarray          # 각 요소가 속한 구간 번호 (n-1,)
    segments: list = field(default_factory=list)

    @property
    def n_nodes(self) -> int:
        return len(self.s)

    @property
    def length(self) -> float:
        return float(self.s[-1] - self.s[0])

    def segment_bounds(self):
        """각 구간의 (시작 s, 끝 s) 목록."""
        edges = [0.0]
        for seg in self.segments:
            edges.append(edges[-1] + seg.length)
        return list(zip(edges[:-1], edges[1:]))

    def node_max(self, key: str) -> np.ndarray:
        """절점 값 = 인접한 두 요소 값 중 큰 값 (오차 척도 계산용)."""
        p = self.props[key]
        return np.maximum(np.r_[p[0], p], np.r_[p, p[-1]])

    def with_nodes(self, s_new: np.ndarray) -> "Mesh":
        """같은 구간 구성으로 절점 위치만 바꾼 새 메쉬 (적응 메쉬용).

        s_new 는 모든 구간 경계를 절점으로 포함해야 한다.
        """
        bounds = self.segment_bounds()
        mid = 0.5 * (s_new[:-1] + s_new[1:])
        seg_of_elem = np.zeros(len(mid), dtype=int)
        for k, (a, b) in enumerate(bounds):
            seg_of_elem[(mid >= a) & (mid <= b)] = k
        props = {key: _segment_props(self.segments)[key][seg_of_elem] for key in self.props}
        return Mesh(np.asarray(s_new, float), props, seg_of_elem, list(self.segments))


def _one_segment_props(seg: Segment) -> dict:
    """구간 하나의 단위길이 물성 (플로트를 펴 바른 효과 포함)."""
    mat = seg.material
    area = np.pi * mat.diameter ** 2 / 4.0
    p = dict(
        EA=mat.EA,
        EI=mat.EI,
        m=mat.mass,
        ma=mat.added_mass,
        w=mat.wet_weight,
        d=mat.diameter,
        cdn_d=mat.Cdn * mat.diameter,                # 법선 항력: ½ρ (Cdn·d) v|v|
        cdt_pd=mat.Cdt * np.pi * mat.diameter,       # 접선 항력: ½ρ (Cdt·πd) u|u|
        rhoA=RHO_W * area,                           # 배제 질량 (식 2 의 ¼ρπd²)
    )
    for flt, count in seg.floats:
        per_len = count / seg.length                 # 단위길이 당 플로트 개수
        a_f = np.pi * flt.d_eq ** 2 / 4.0            # 투영면적
        p["m"] += flt.mass * per_len
        p["ma"] += flt.added_mass * per_len
        p["w"] += flt.wet_weight * per_len
        p["cdn_d"] += flt.Cdn * a_f * per_len
        p["cdt_pd"] += flt.Cdt * a_f * per_len
        p["rhoA"] += (flt.mass - flt.wet_weight / GRAV) * per_len   # 배제 질량
    return p


def _segment_props(segments) -> dict:
    """구간 번호로 인덱싱할 수 있는 물성 배열 {이름: (구간 수,) 배열}."""
    all_p = [_one_segment_props(seg) for seg in segments]
    return {key: np.array([p[key] for p in all_p]) for key in all_p[0]}


def build_mesh(segments: list) -> Mesh:
    """구간 목록 → 균일 간격(구간마다 따로) 메쉬.

    예) [Segment(TOW_CABLE, 723, ds=1), Segment(ARRAY, 273.9, ds=1), ...]
    """
    s_list = [0.0]
    seg_of_elem = []
    for k, seg in enumerate(segments):
        ne = seg.n_elements()
        s0 = s_list[-1]
        s_list.extend(list(s0 + seg.length * np.arange(1, ne + 1) / ne))
        seg_of_elem.extend([k] * ne)
    seg_of_elem = np.array(seg_of_elem, dtype=int)
    table = _segment_props(segments)
    props = {key: val[seg_of_elem] for key, val in table.items()}
    return Mesh(np.array(s_list), props, seg_of_elem, list(segments))


def describe(mesh: Mesh) -> str:
    """메쉬 요약 문자열."""
    lines = [f"전체 길이 {mesh.length:.2f} m, 절점 {mesh.n_nodes} 개, 요소 {mesh.n_nodes - 1} 개"]
    for k, (seg, (a, b)) in enumerate(zip(mesh.segments, mesh.segment_bounds())):
        ne = int(np.sum(mesh.seg_of_elem == k))
        fl = ", ".join(f"{c}x{f.name}" for f, c in seg.floats)
        lines.append(f"  [{k}] {seg.label or seg.material.name:34s} s={a:8.2f}~{b:8.2f} m,"
                     f" 요소 {ne:4d} 개" + (f"  (+ {fl})" if fl else ""))
    return "\n".join(lines)
