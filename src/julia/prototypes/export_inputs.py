"""สร้าง input ขนาดจริงของ matching kernel ให้ทั้ง numba และ Julia ใช้ชุดเดียวกัน (ไฟล์ .bin ดิบ)

    uv run python src/julia/prototypes/export_inputs.py

ขนาดตาม configs/calibrated.toml: HH 3000, C-firm 100, bank 10, Z = 5 (สินค้า/แรงงาน), 3 (สินเชื่อ)
array 2 มิติเขียนแบบ C-order (แถว = agent) ฝั่ง Julia อ่านเป็น (Z, n) โดยไม่ต้อง transpose
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "data"
N_H, N_F, N_B = 3000, 100, 10
Z_GOODS, Z_LABOR, Z_CREDIT = 5, 5, 3


def save(name: str, array: np.ndarray, manifest: list[str]) -> None:
    array = np.ascontiguousarray(array)
    array.tofile(OUT / f"{name}.bin")
    manifest.append(f"{name} {array.dtype.name} {' '.join(map(str, array.shape))}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    m: list[str] = []
    # ตลาดแรงงาน: คนว่างงาน 300 คน (10%) ตำแหน่งว่างรวม ~ 250
    save("lab_searchers", rng.permutation(N_H)[:300].astype(np.int64), m)
    save("lab_sampled", rng.integers(0, N_F, (300, Z_LABOR)), m)
    save("lab_reservation", rng.uniform(0.5, 1.5, N_H), m)
    save("lab_offer", rng.uniform(0.6, 1.4, N_F), m)
    save("lab_vacancies", rng.poisson(2.5, N_F).astype(np.int64), m)
    # ตลาดสินค้า: ทุก HH ซื้อ สต็อกรวม ≈ 85% ของอุปสงค์ (ให้ของหมดบางราย)
    price = rng.uniform(0.9, 1.1, N_F)
    budget = rng.uniform(0.5, 1.5, N_H)
    save("gd_buyers", rng.permutation(N_H).astype(np.int64), m)
    save("gd_budget", budget, m)
    save("gd_supplier", rng.integers(0, N_F, N_H), m)
    save("gd_candidates", rng.integers(0, N_F, (N_H, Z_GOODS - 1)), m)
    save("gd_switch", rng.uniform(size=N_H), m)
    save("gd_price", price, m)
    save("gd_stock", rng.uniform(0.4, 1.6, N_F) * 0.85 * budget.sum() / price.mean() / N_F, m)
    # ตลาดสินเชื่อ: firm 100 รายขอกู้
    save("cr_borrowers", rng.permutation(N_F).astype(np.int64), m)
    save("cr_need", rng.uniform(50, 500, N_F), m)
    save("cr_candidates", rng.integers(0, N_B, (N_F, Z_CREDIT)), m)
    save("cr_quote", rng.uniform(0.005, 0.03, (N_F, Z_CREDIT)), m)
    save("cr_service", np.where(rng.uniform(size=N_F) < 0.3, np.inf, rng.uniform(5, 40, N_F)), m)
    save("cr_leverage", rng.uniform(100, 600, N_F), m)
    save("cr_capacity", rng.uniform(1500, 4000, N_B), m)
    save("cr_share", np.full(N_F, 0.05), m)
    (OUT / "manifest.txt").write_text("\n".join(m) + "\n")
    print(f"เขียน {len(m)} array ที่ {OUT}")


if __name__ == "__main__":
    main()
