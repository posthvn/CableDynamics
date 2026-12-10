"""
모든 그림을 차례로 재현한다.

    python run_all.py            # 전체 (보통 PC 에서 30~60 분)
    python run_all.py --quick    # 각 동적 해석을 짧게 (코드가 도는지만 확인, 수 분)

결과 그림은 results/ 폴더에 저장된다.
"""

import argparse
import subprocess
import sys
import time
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def run(args):
    t0 = time.time()
    print("\n" + "=" * 78 + f"\n$ python {' '.join(args)}\n" + "=" * 78, flush=True)
    subprocess.run([sys.executable] + args, cwd=HERE, check=True)
    print(f"--- {args[0]} 완료 ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="짧은 해석으로 빠르게 확인")
    q = ap.parse_args().quick
    run(["check_catenary.py"])                                          # 검증: 현수선 해석해
    run(["fig01_spectral_radius.py"])                                   # 표 1, 그림 1
    run(["fig02_adaptive_relaxation.py"])                               # 그림 2
    run(["fig03_05_towed_array.py"] + (["--dt", "4"] if q else []))     # 그림 3, 4, 5
    if q:
        run(["fig06_07_deepwater_mooring.py", "--tend", "60"])         # 그림 6, 7
        run(["fig08_09_chain_mooring.py", "--tend", "20"])             # 그림 8, 9
    else:
        run(["fig06_07_deepwater_mooring.py", "--ref"])
        run(["fig08_09_chain_mooring.py", "--dense"])


if __name__ == "__main__":
    main()
