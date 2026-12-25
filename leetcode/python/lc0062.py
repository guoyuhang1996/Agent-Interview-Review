"""LC 62 · 不同路径 / 网格计数
https://leetcode.cn/problems/unique-paths/
m×n 正尺寸网格，从左上到右下，每步只能向下或向右，求路径数。
例子　3×3 → 6。共走 4 步，只要决定哪 2 步向下。
易错　路径共走 m+n−2 步。单行、单列、单格都只有一种走法。
追问　有障碍物时？遇到障碍就把该格 dp 设为 0，组合数法不再直接适用。"""




# A · 组合数   时间 O(min(m,n)) 次乘除 / 辅助空间 O(1) 个整数
# 所有路径都由固定个数的向下和向右组成。选出向下的位置就唯一确定一条路径。这里按整数运算次数计，实际大整数有额外开销。
def solve_a(m, n):
    total = m+n-2
    k = min(m-1,n-1)
    ans = 1
    for i in range(1,k+1):
        ans = ans*(total-i+1)//i
    return ans


# B · 逐行滚动   时间 O(mn) / 辅助空间 O(n)
# 第一行只能从左走来。每次更新时 dp[j] 还是上一行的方案数，dp[j−1] 已是本行左邻的方案数，两方向相加。
def solve_b(m, n):
    dp = [1]*n
    for _ in range(1,m):
        for j in range(1,n):
            dp[j] += dp[j-1]
    return dp[-1]
