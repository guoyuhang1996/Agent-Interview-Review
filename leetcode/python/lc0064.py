"""LC 64 · 最小路径和 / 网格最优化
https://leetcode.cn/problems/minimum-path-sum/
非空非负权网格，从左上到右下，只能向右或向下，最小化经过的数字之和，含起点和终点。
例子　[[1,3],[2,1]] → 4。走下再右得到 1+2+1。
易错　求最小时，越界的代价应视为无穷大。不要让路径从边界外免费进入。
追问　要还原路径？保留二维表，从终点逐步选择代价较小的上方或左方前驱。"""

from math import inf


# A · 二维表   时间 O(mn) / 辅助空间 O(mn)
# 到达每格的最后一步只能来自上方或左方。用额外一圈无穷大作为边界，只给起点上方一个 0 作为入口。
def solve_a(grid):
    m,n = len(grid),len(grid[0])
    dp = [[inf]*(n+1) for _ in range(m+1)]
    dp[0][1] = 0
    for i,row in enumerate(grid,1):
        for j,x in enumerate(row,1):
            dp[i][j] = min(dp[i-1][j],dp[i][j-1])+x
    return dp[m][n]


# B · 滚动一行   时间 O(mn) / 辅助空间 O(n)
# 保留一行。更新前的 dp[j] 表示上方，已更新的 dp[j−1] 表示左方。先置第一个入口为零，之后第一列只能从上方来。
def solve_b(grid):
    dp = [inf]*len(grid[0])
    dp[0] = 0
    for row in grid:
        for j,x in enumerate(row):
            left = dp[j-1] if j else inf
            dp[j] = min(dp[j],left)+x
    return dp[-1]
