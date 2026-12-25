"""LC 300 · 最长递增子序列 / 结尾 DP 与二分
https://leetcode.cn/problems/longest-increasing-subsequence/
可跳过元素但不能调换顺序，求严格递增的最长子序列长度。
例子　[3,5,2,4,6] → 3。最小结尾表从 [3,5] 变为 [2,5]、[2,4]、[2,4,6]。
易错　严格递增用 bisect_left。tails 中不同长度的结尾未必来自同一条序列。
追问　要求非递减？改用 bisect_right，使相等元素也能延长序列。"""

from bisect import bisect_left


# A · 枚举上一个位置   时间 O(n²) / 辅助空间 O(n)
# dp[i] 必须以第 i 个元素结尾。从所有比它小且在它之前的元素中，选择能接出的最长长度。最终答案在所有结尾中取大。
def solve_a(nums):
    dp = [1]*len(nums)
    for i,x in enumerate(nums):
        for j in range(i):
            if nums[j] < x:
                dp[i] = max(dp[i],dp[j]+1)
    return max(dp, default=0)


# B · 最小结尾表加二分   时间 O(n log(n+1)) / 辅助空间 O(n)
# tails[j] 记录长度 j+1 能达到的最小结尾。越小越容易续接。找到第一个 ≥ x 的位置替换，若不存在就延长一位。
def solve_b(nums):
    tails = []
    for x in nums:
        i = bisect_left(tails,x)
        if i == len(tails):
            tails.append(x)
        else:
            tails[i] = x
    return len(tails)
