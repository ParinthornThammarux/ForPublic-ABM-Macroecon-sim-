"""สภาพแวดล้อม: Python ที่ใช้ต้องเป็น 3.14 ขึ้นไป (Plan.md §1.4)"""

import sys


def test_project_runs_on_python_3_14_or_newer() -> None:
    assert sys.version_info >= (3, 14)
