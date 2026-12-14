"""สร้าง snapshot ของ golden regression ใหม่: `uv run python tests/engine/regenerate_snapshots.py`

รันเฉพาะเมื่อ **เปลี่ยนโมเดลโดยตั้งใจ** (สมการ, ลำดับ step, ค่า default หรือเปลี่ยน numpy) แล้วบอกใน
commit ว่าเหตุใด snapshot เปลี่ยน (CLAUDE.md: Testing tiers) ห้ามอัปเดตเพื่อให้ test ผ่านโดยไม่รู้สาเหตุ
"""

import json

from test_regression import SCENARIOS, golden_run, snapshot_path

if __name__ == "__main__":
    for scenario in SCENARIOS:
        data = golden_run(scenario)
        path = snapshot_path(scenario)
        path.write_text(json.dumps(data, indent=1))
        print(f"เขียน {path.name} ({len(data['series'])} series × {len(data['index'])} periods)")
