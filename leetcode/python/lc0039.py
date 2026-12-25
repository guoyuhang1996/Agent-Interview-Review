"""LC 39 · 组合总和 / 可重复选取的组合
https://leetcode.cn/problems/combination-sum/
互异正整数中每个可重复选，列出和等于目标值的全部组合。顺序不同算同一组。
例子　[2,3,6,7], 7 → [[2,2,3],[7]]。再次选 2 时起点仍为 0。
易错　递归传 i 可复用，传 i+1 只能用一次。允许负数或零会破坏终止条件。
追问　只求组合个数？外层枚举候选数，内层金额递增，dp[s] 加上 dp[s−x]。"""




# A · 按下标递增扩展   时间 O(n log n+nV+Z) / 辅助空间 O(n+d)
# V 是被访问的搜索节点数，Z 是输出元素总数，d 是最大选取个数。固定选择次序去重；排序后若当前数已超额，后面的数也不用再试。
def solve_a(candidates, target):
    a = sorted(candidates)
    ans, path = [], []
    def dfs(start, remain):
        if remain == 0:
            ans.append(path.copy())
            return
        for i in range(start,len(a)):
            if a[i] > remain:
                break
            path.append(a[i])
            dfs(i,remain-a[i])
            path.pop()
    dfs(0,target)
    return ans


# B · 每种数决定次数   时间 O(V·(d+1)+Z) 上界 / 辅助空间 O(n+d)
# 每层固定一个数，枚举它用 0 到剩余金额整除该数的次数。递归深度只取决于候选种类数 n。两法最坏都可能指数增长，V 分别按本法统计。
def solve_b(candidates, target):
    ans, path = [], []
    def dfs(i, remain):
        if remain == 0:
            ans.append(path.copy())
            return
        if i == len(candidates):
            return
        x = candidates[i]
        old = len(path)
        for count in range(remain//x+1):
            dfs(i+1,remain-count*x)
            path.append(x)
        del path[old:]
    dfs(0,target)
    return ans
