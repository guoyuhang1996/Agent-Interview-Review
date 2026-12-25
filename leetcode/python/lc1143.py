"""LC 1143 · 最长公共子序列 / 双序列 DP
https://leetcode.cn/problems/longest-common-subsequence/
在两个字符串中按原顺序选出相同的字符序列，允许跳过，求最大长度。
例子　abcde 与 ace → 3。跳过 b 和 d 后正好匹配。
易错　末尾字符不同也保留历史最优。只有最长公共连续子串才会在不匹配时把当前匹配长度清零。
追问　要输出一条序列？从二维表右下角回溯，相等走左上并记录，否则走较大邻居。"""




# A · 二维前缀表   时间 O(mn) / 辅助空间 O(mn)
# dp[i][j] 是两段前缀的最优值。末字符相同，左上角加 1。不同则至少丢掉一边的末字符，比较上方和左方。
def solve_a(a, b):
    dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            if x == y:
                dp[i][j] = dp[i-1][j-1]+1
            else:
                dp[i][j] = max(dp[i-1][j],dp[i][j-1])
    return dp[-1][-1]


# B · 单行加左上角备份   时间 O(mn) / 辅助空间 O(min(m,n))
# 把短串放到列上。每次覆盖 dp[j] 前保存它，下一格的左上角恰好就是这个旧值。只求长度时更省内存。
def solve_b(a, b):
    if len(a) < len(b):
        a,b = b,a
    dp = [0]*(len(b)+1)
    for x in a:
        diagonal = 0
        for j,y in enumerate(b,1):
            above = dp[j]
            dp[j] = diagonal+1 if x == y else max(above,dp[j-1])
            diagonal = above
    return dp[-1]
