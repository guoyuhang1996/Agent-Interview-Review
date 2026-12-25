"""LC 46 · 全排列 / 排列回溯
https://leetcode.cn/problems/permutations/
给互不相同的整数，返回每一种完整排列。
例子　[1,2] → [[1,2],[2,1]]。每个位置都可以选择任何未使用的数。
易错　保存答案必须复制当前路径。否则后续撤销操作会把答案也改掉。
追问　若有重复数，排序后同层跳过未使用的相同前驱，或用频次表枚举。"""




# A · 使用标记数组   时间 O(n·n!) / 辅助空间 O(n)
# 路径长度就是下一个要填的位置。用 used 表示本路径已用过哪些下标。递归返回时，同时撤销路径和标记。
def solve_a(nums):
    ans, path = [], []
    used = [False]*len(nums)
    def dfs():
        if len(path) == len(nums):
            ans.append(path.copy())
            return
        for i,x in enumerate(nums):
            if used[i]:
                continue
            used[i] = True
            path.append(x)
            dfs()
            path.pop()
            used[i] = False
    dfs()
    return ans


# B · 交换固定前缀   时间 O(n·n!) / 辅助空间 O(n) 递归栈
# 下标 i 之前已经确定，从后缀挑一个数交换到 i。回溯时交换回来，保证下一分支从原始状态开始。
def solve_b(nums):
    ans = []
    def dfs(i):
        if i == len(nums):
            ans.append(nums.copy())
            return
        for j in range(i,len(nums)):
            nums[i],nums[j] = nums[j],nums[i]
            dfs(i+1)
            nums[i],nums[j] = nums[j],nums[i]
    dfs(0)
    return ans
