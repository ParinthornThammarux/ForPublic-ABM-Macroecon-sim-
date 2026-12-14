"""Type alias ของ numpy array ที่ใช้ทั้งโปรเจกต์ (CLAUDE.md: type hints ด้วย numpy.typing.NDArray)"""

import numpy as np
from numpy.typing import NDArray

type F64 = NDArray[np.float64]
type I64 = NDArray[np.int64]
type BoolArray = NDArray[np.bool_]
