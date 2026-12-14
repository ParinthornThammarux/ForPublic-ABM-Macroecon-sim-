"""Moment ของวัฏจักรสินเชื่อและความสูญเสียสำหรับ validation นอกตัวอย่าง

รายละเอียด: docs/validation/out_of_sample.md ฝั่งข้อมูลจริง
(`fetch_validation_moments.py`) และฝั่งโมเดล (`out_of_sample.py`) ใน analysis/validation/
ต้องใช้ฟังก์ชันชุดนี้เหมือนกัน เพื่อให้นิยามตรงกันทุกตัว
moment ชุดนี้ไม่อยู่ใน loss ของ calibrator (`abm.experiments.calibration`)
จึงเป็นชุดตรวจ (held-out) ห้ามเพิ่มเข้า loss โดยไม่หาชุดตรวจชุดใหม่
"""

from collections.abc import Sequence

import numpy as np

from abm._typing import F64
from abm.observers.moments import autocorrelation, cross_correlation, hp_filter

MOMENT_NAMES = (
    "corr_loss_y_lag0",
    "corr_loss_y_lag2",
    "corr_loss_y_lag4",
    "autocorr_loss_cycle",
    "cv_loss_rate",
    "rel_sigma_loans",
    "corr_loans_y_lead4",
    "corr_loans_y_lag4",
)


def uniform_kernel(quarters: int) -> F64:
    """kernel ทยอยเป็นงวดเท่ากัน `quarters` ไตรมาส (delay 0 … quarters − 1)"""
    if quarters < 1:
        msg = f"quarters ต้อง ≥ 1 ได้ {quarters}"
        raise ValueError(msg)
    return np.full(quarters, 1.0 / quarters)


def kernel_from_bins(weights: Sequence[float], delays: Sequence[int]) -> F64:
    """kernel จากการกระจายของเวลาหน่วง: `weights[i]` = ส่วนของ loss ที่รับรู้หลังผิดนัด `delays[i]` ไตรมาส

    น้ำหนักถูก normalize ให้รวมเป็น 1 (loss ไม่หายและไม่เพิ่ม)"""
    w = np.asarray(weights, dtype=float)
    if len(w) != len(delays) or np.any(w < 0) or w.sum() <= 0:
        msg = "weights ต้องไม่ติดลบ รวม > 0 และยาวเท่า delays"
        raise ValueError(msg)
    if min(delays) < 0:
        msg = "delay ต้อง ≥ 0"
        raise ValueError(msg)
    kernel = np.zeros(max(delays) + 1)
    for weight, delay in zip(w / w.sum(), delays, strict=True):
        kernel[delay] += weight
    return kernel


def chargeoff_rate_kernel(loss: F64, loans: F64, exposure: F64, kernel: F64) -> F64:
    """อัตรา charge-off รายไตรมาสของ 1 run (Plan.md §10.3 ชั้น 0)

    ความสูญเสียที่เกิดตอน firm ล้ม (`loss`) ถูกรับรู้เป็น charge-off ตามการกระจายของเวลาหน่วง `kernel`
    CO_t = Σ_k kernel[k] · loss_{t−k} (ก่อนไตรมาสที่ 0 ถือเป็นศูนย์) แล้วหารด้วย `loans + exposure`
    (ตัวหารเดียวกับ `loan_loss_rate` ของ engine) kernel = [1] ได้ `loan_loss_rate` เดิมทุกค่า

    เป็นการเปลี่ยนนิยามของตัวชี้วัด ไม่เปลี่ยนผลของโมเดล (bank ถูกกระทบทั้งก้อนตอนล้มเหมือนเดิม)
    ข้อมูลจริงเป็น charge-off ในบัญชีธนาคารซึ่งตามหลังการผิดนัด
    kernel ต้องมาจากข้อมูลอิสระ ไม่ใช่จูนให้ผ่านชุดตรวจ (`configs/validation/chargeoff_timing.toml`)
    """
    kernel = np.asarray(kernel, dtype=float)
    if len(kernel) < 1 or np.any(kernel < 0) or not np.isclose(kernel.sum(), 1.0):
        msg = "kernel ต้องไม่ติดลบและรวมเป็น 1"
        raise ValueError(msg)
    charged = np.convolve(loss, kernel)[: len(loss)]
    base = loans + exposure
    return np.divide(charged, base, out=np.zeros_like(charged), where=base > 0)


def chargeoff_rate(loss: F64, loans: F64, exposure: F64, quarters: int) -> F64:
    """`chargeoff_rate_kernel` ที่ทยอยเป็นงวดเท่ากัน `quarters` ไตรมาส (W; `quarters = 1` = loss ทันที)"""
    return chargeoff_rate_kernel(loss, loans, exposure, uniform_kernel(quarters))


def cycles(y_log: F64, loans_log: F64, loss: F64) -> tuple[F64, F64, F64]:
    """cycle (HP, λ = 1600) ของ log GDP จริง, log สินเชื่อ และอัตราความสูญเสียแบบระดับ"""
    return hp_filter(y_log)[1], hp_filter(loans_log)[1], hp_filter(loss)[1]


def moments_from_cycles(y: F64, loans: F64, loss_cycle: F64, loss: F64) -> dict[str, float]:
    """moment 8 ตัวจาก cycle ที่กรองแล้ว และระดับของ `loss` (ใช้ CV) ค่าที่นิยามไม่ได้เป็น NaN"""
    mean_loss = float(np.mean(loss))
    sigma_y = float(np.std(y, ddof=1))
    return {
        "corr_loss_y_lag0": cross_correlation(loss_cycle, y, 0),
        "corr_loss_y_lag2": cross_correlation(loss_cycle, y, 2),
        "corr_loss_y_lag4": cross_correlation(loss_cycle, y, 4),
        "autocorr_loss_cycle": autocorrelation(loss_cycle, 1) if np.std(loss_cycle) > 0 else np.nan,
        "cv_loss_rate": float(np.std(loss, ddof=1) / mean_loss) if mean_loss > 0 else np.nan,
        "rel_sigma_loans": float(np.std(loans, ddof=1) / sigma_y) if sigma_y > 0 else np.nan,
        "corr_loans_y_lead4": cross_correlation(loans, y, -4),
        "corr_loans_y_lag4": cross_correlation(loans, y, 4),
    }


def credit_loss_moments(y_log: F64, loans_log: F64, loss: F64) -> dict[str, float]:
    """moment 8 ตัวจากอนุกรมระดับของ log GDP จริง, log สินเชื่อ และอัตราความสูญเสีย"""
    y, loans, loss_cycle = cycles(y_log, loans_log, loss)
    return moments_from_cycles(y, loans, loss_cycle, loss)
