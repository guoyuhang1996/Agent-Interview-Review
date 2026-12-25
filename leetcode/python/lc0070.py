"""LC 70 · 爬楼梯 / 一维计数 DP
https://leetcode.cn/problems/climbing-stairs/
每次走一级或两级，到第 n 级有多少种顺序？n≥1。
例子　n=4 → 5。最后一步走 1 的有 3 种，走 2 的有 2 种。
易错　dp[0]=1 表示原地不动有一种方案。设成 0 会漏掉直接跨两级。
追问　一次还能走 3 级？再加上 dp[i−3]，只取合法下标。"""




# A · 数组递推   时间 O(n) / 辅助空间 O(n)
# dp[i] 表示恰好到第 i 级的方案数。按最后一步分类，两类互斥且覆盖所有走法，所以相加。
def solve_a(n):
    dp = [1] * (n+1)
    for i in range(2,n+1):
        dp[i] = dp[i-1] + dp[i-2]
    return dp[n]


# B · 滚动两个状态   时间 O(n) / 辅助空间 O(1)
# 递推只读前两项。每算出一项，原来的较早项就不会再用，两个变量同时前移即可。
def solve_b(n):
    a,b = 1,1
    for _ in range(2,n+1):
        a,b = b,a+b
    return b
