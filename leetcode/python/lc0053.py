"""LC 53 · 最大子数组和 / 连续段与前缀和
https://leetcode.cn/problems/maximum-subarray/
在非空整数数组中找和最大的非空连续段，返回其和。
例子　[-3,-1,-2] → −1。不能什么都不选。
易错　若用前缀和，先计算当前答案再更新最小前缀，避免选出空段。
追问　要输出区间？前缀法同时保存最小前缀位置，刷新答案时记录两个端点。"""

from math import inf


# A · 前缀差最大化   时间 O(n) / 辅助空间 O(1)
# 固定右端，子数组和为当前前缀减去之前某个前缀。要让差最大，保留之前最小的前缀和即可。
def solve_a(nums):
    prefix = low = 0
    best = -inf
    for x in nums:
        prefix += x
        best = max(best, prefix-low)
        low = min(low,prefix)
    return best


# B · Kadane 算法   时间 O(n) / 辅助空间 O(1)
# end 是必须以当前位置结尾的最优和。前一段若为负，接上只会拖累当前值，直接从当前重新开始。全局答案另存。
def solve_b(nums):
    end = 0
    best = -inf
    for x in nums:
        end = max(x,end+x)
        best = max(best,end)
    return best
