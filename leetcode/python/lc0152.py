"""LC 152 · 乘积最大子数组 / 最大最小双状态
https://leetcode.cn/problems/maximum-product-subarray/
非空整数数组中，求乘积最大的非空连续段的乘积。
例子　[-2,3,-4] → 24。处理 3 后最小值为 −6，乘 −4 反而成为最大值。
易错　更新最大和最小时必须使用同一轮旧值。0 可以单独成为答案。
追问　为什么不能套 53 只记最大？乘负数会反序，旧最小值可能变为新最大值。"""

from math import inf


# A · 正反两遍扫描   时间 O(n) / 辅助空间 O(1)
# 零将数组切段。非零整数绝对值至少为 1。负数个数为偶数可取整段，为奇数时比较去掉第一个负数及之前、去掉最后一个负数及之后。双向扫描也处理单元素。
def solve_a(nums):
    best = -inf
    for seq in (nums, reversed(nums)):
        prod = 1
        for x in seq:
            prod *= x
            best = max(best,prod)
            if prod == 0:
                prod = 1
    return best


# B · 同时维护两个极值   时间 O(n) / 辅助空间 O(1)
# 以当前位置结尾的区间要么只有 x，要么由上轮区间乘 x 得到。极值只会来自 x、旧最小乘 x、旧最大乘 x 三者。此法也适用于小数。
def solve_b(nums):
    lo = hi = 1
    best = -inf
    for x in nums:
        options = (x,lo*x,hi*x)
        lo,hi = min(options),max(options)
        best = max(best,hi)
    return best
