"""LC 198 · 打家劫舍 / 相邻互斥 DP
https://leetcode.cn/problems/house-robber/
选择若干互不相邻的位置，使非负金额之和最大。
例子　[2,7,9,3,1] → 12，取 2、9、1。前 3 间最优为 max(7,2+9)=11。
易错　选择当前位置时只能加上前 i−2 间的最优值，不能直接加前一个最优值。
追问　首尾也相邻？分别排除首间和尾间做两次，单间单独处理。"""




# A · 按前缀建表   时间 O(n) / 辅助空间 O(n)
# dp[i] 是前 i 间的最优值。跳过第 i 间保留 dp[i−1]，选择它就必须跳过前一间。两种方案取大。
def solve_a(nums):
    dp = [0]*(len(nums)+1)
    for i,x in enumerate(nums,1):
        take = x + (dp[i-2] if i >= 2 else 0)
        dp[i] = max(dp[i-1], take)
    return dp[-1]


# B · 选与不选两个状态   时间 O(n) / 辅助空间 O(1)
# take 表示一定选当前，skip 表示一定不选。新 take 只能从旧 skip 转移，新 skip 可取上轮两者中更大者。
def solve_b(nums):
    take = skip = 0
    for x in nums:
        take, skip = skip+x, max(take,skip)
    return max(take,skip)
