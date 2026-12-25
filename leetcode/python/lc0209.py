"""LC 209 · 长度最小的子数组 / 最短达标窗口
https://leetcode.cn/problems/minimum-size-subarray-sum/
在正整数数组中找和至少为正数 target 的最短连续段长度，无解返回 0。
例子　7, [2,3,1,2,4,3] → 2。最后 [4,3] 刚好够。
易错　达标后用 while 连续缩窗，先更新答案再移除左端。
追问　有负数时单调性失效，可换成前缀和加单调队列，参考第 862 题。"""

from bisect import bisect_left


# A · 前缀和二分   时间 O(n log n) / 辅助空间 O(n)
# 前缀和严格递增。固定左边界 i，寻找第一个前缀和 ≥ prefix[i]+target 的右边界 j，长度是 j−i。
def solve_a(target, nums):
    prefix = [0]
    for x in nums:
        prefix.append(prefix[-1]+x)
    best = len(prefix)
    for i in range(len(nums)):
        j = bisect_left(prefix, prefix[i]+target, i+1)
        if j < len(prefix):
            best = min(best, j-i)
    return best if best < len(prefix) else 0


# B · 达标后尽量缩短   时间 O(n) / 辅助空间 O(1)
# 每次扩右端后，达标就尝试去掉左端。正数保证去掉一个数只会让和变小，已经尝试过的左端不可能在将来得到更短答案。
def solve_b(target, nums):
    left = total = 0
    best = len(nums)+1
    for r,x in enumerate(nums):
        total += x
        while total >= target:
            best = min(best, r-left+1)
            total -= nums[left]
            left += 1
    return best if best <= len(nums) else 0
