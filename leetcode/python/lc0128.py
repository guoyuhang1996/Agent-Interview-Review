"""LC 128 · 最长连续序列 / 集合找起点
https://leetcode.cn/problems/longest-consecutive-sequence/
给无序整数数组，求能组成的最长连续整数段长度。原位置不限，要求线性时间。
例子　[9,2,1,3,2] → 3。只有 1 会向后数完整的 1、2、3。
易错　遍历去重后的集合。遍历原数组可能重复扫描同一段。
追问　为什么嵌套循环仍是线性？每个非起点只被所属段的起点向后扫到一次。"""




# A · 排序后计数   时间 O(n log n) / 辅助空间 O(n)
# 相同数跳过，相差 1 续接，其余重开。用来验证思路，未达到题目的线性要求。
def solve_a(nums):
    run = best = 0
    prev = None
    for x in sorted(nums):
        if x == prev:
            continue
        run = run + 1 if prev is not None and x == prev + 1 else 1
        best = max(best, run)
        prev = x
    return best


# B · 只从段首出发   时间 O(n) / 辅助空间 O(n)
# 若 x−1 存在，x 一定不是段首。每个段首一直走到第一个缺失的数，两者之差就是长度。
def solve_b(nums):
    values = set(nums)
    best = 0
    for start in values:
        if start - 1 in values:
            continue
        end = start + 1
        while end in values:
            end += 1
        best = max(best, end - start)
    return best
