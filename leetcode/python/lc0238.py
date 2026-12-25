"""LC 238 · 除自身以外数组的乘积 / 前后缀分解
https://leetcode.cn/problems/product-of-array-except-self/
每个位置返回除自己外其余元素的乘积，不能用除法，要求线性时间。
例子　[2,0,4] → [0,8,0]。中间位置的左积为 2，右积为 4。
易错　先写当前答案，再把当前数乘进累计值。空乘积为 1。
追问　两个零怎么办？任何位置的其余元素里至少还有一个零，两种方法都自然得到全零。"""




# A · 前缀表和后缀表   时间 O(n) / 辅助空间 O(n)
# left[i] 只乘左侧，right[i] 只乘右侧。两个互不重叠的区间合在一起恰好漏掉 i。
def solve_a(nums):
    n = len(nums)
    left, right = [1]*n, [1]*n
    for i in range(1, n):
        left[i] = left[i-1] * nums[i-1]
    for i in range(n-2, -1, -1):
        right[i] = right[i+1] * nums[i+1]
    return [a*b for a,b in zip(left, right)]


# B · 复用输出数组   时间 O(n) / 辅助空间 O(1)
# 先在答案中写左积，再从右向左用单个变量维护右积。右积用完才更新，所以不需要第二张表。
def solve_b(nums):
    ans = [1] * len(nums)
    left = right = 1
    for i, x in enumerate(nums):
        ans[i] = left
        left *= x
    for i in range(len(nums)-1, -1, -1):
        ans[i] *= right
        right *= nums[i]
    return ans
