# golden regression ระดับ trajectory (Plan.md §1.5 M7): Julia สร้าง state เริ่มต้นจาก config + seed ของแต่ละ case
# (`<case>.job`) แล้วรันทีละไตรมาสเทียบ digest ของ state ทั้งโมเดลกับที่ Python core บันทึกไว้ก่อนถูกลบ
# (`<case>.digests`: tag `python-core-final`) fixture ชุดนี้ของ Python core เดิม **ห้ามสร้างใหม่** ถ้าตั้งใจเปลี่ยนโมเดล
# (สมการใหม่) ให้เพิ่ม case ใหม่ที่ Julia สร้าง และบอกเหตุผลใน commit (CLAUDE.md: Golden regression, กฎข้อ 9)

"""รันทุก case ใน `dir/runs.txt` คืน (จำนวนไตรมาสที่รัน, [(case, ไตรมาสแรกที่ไม่ตรง)])"""
function replay_runs(dir::AbstractString)
    quarters = 0
    mismatches = Tuple{String,Int}[]
    for line in eachline(joinpath(dir, "runs.txt"))
        name, periods = split(line, '|')
        want = readlines(joinpath(dir, name * ".digests"))
        length(want) == parse(Int, periods) + 1 || error("$name: จำนวน digest ไม่ตรงกับจำนวนไตรมาส")
        m, _ = ABMEngine.load_job(joinpath(dir, name * ".job"))
        ABMEngine.model_digest(m) == want[1] || (push!(mismatches, (name, -1)); continue)
        for k in 2:length(want)
            ABMEngine.run_period!(m)  # step 15 ตรวจ SFC invariants ทุกไตรมาส: ละเมิด = throw
            quarters += 1
            if ABMEngine.model_digest(m) != want[k]
                push!(mismatches, (String(name), k - 1))
                break
            end
        end
    end
    return quarters, mismatches
end
