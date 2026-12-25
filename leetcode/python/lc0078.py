"""LC 78 · 子集 / 选或不选
https://leetcode.cn/problems/subsets/
给互异整数，返回所有子集，包括空集。子集内部顺序不影响结果。
例子　[1,2] → [[],[1],[2],[1,2]]。两个独立的二选一共有四种结果。
易错　同一组元素不需要不同排列，每个下标只决策一次。
追问　只要大小为 k 的子集？选满 k 个就记录，剩余个数不够时提前返回。"""




# A · 二叉决策树   时间 O(n·2ⁿ) / 辅助空间 O(n)
# 每层只考虑一个数，分成跳过和放入两条路。走到叶子时已经做完所有选择，复制当前路径。
def solve_a(nums):
    ans, path = [], []
    def dfs(i):
        if i == len(nums):
            ans.append(path.copy())
            return
        dfs(i+1)
        path.append(nums[i])
        dfs(i+1)
        path.pop()
    dfs(0)
    return ans


# B · 位掩码枚举   时间 O(n·2ⁿ) / 辅助空间 O(1) 个机器字
# 第 i 位为 1 就选下标 i。每个整数编码恰好对应一个子集，0 对应空集。按掩码能放进机器字估算。
def solve_b(nums):
    ans = []
    for mask in range(1 << len(nums)):
        ans.append([x for i,x in enumerate(nums) if (mask >> i) & 1])
    return ans
