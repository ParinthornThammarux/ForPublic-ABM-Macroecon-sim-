# worker ค้างอยู่: Python ส่งคำสั่ง JSON ทางท่อ stdin และอ่านคำตอบจาก stdout (abm.engine.pool: Plan.md §1.5 M5)
# ข้อความอื่นที่โปรแกรมพิมพ์ออก stdout ถูกส่งไป stderr เพื่อไม่ให้ปนกับโปรโตคอล
using ABMEngine
protocol = stdout
redirect_stdout(stderr)
ABMEngine.serve(stdin, protocol)
