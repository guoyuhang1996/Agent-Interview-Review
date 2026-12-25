"""LC 33 · 搜索旋转排序数组 / 局部有序二分
https://leetcode.cn/problems/search-in-rotated-sorted-array/
严格递增数组旋转后无重复，找目标下标，没有则返回 −1。输入非空。
例子　[4,5,6,1,2], 1 → 3。中点 6 左侧有序，1 不在其中。
易错　判断有序要包含相等，尤其只剩两个数时 mid 可能等于 l。
追问　有重复怎么办？两端与中点相等时无法判断，可收缩两端，最坏 O(n)。"""




# A · 先找最小值再二分   时间 O(log n) / 辅助空间 O(1)
# 与右端比较定位最小值。如果中点更大，断点一定在右侧。以最小值为虚拟下标 0，按正常有序数组二分。
def solve_a(nums, target):
    n = len(nums)
    l, r = 0, n-1
    while l < r:
        m = (l+r)//2
        if nums[m] > nums[r]:
            l = m+1
        else:
            r = m
    offset = l
    l, r = 0, n-1
    while l <= r:
        m = (l+r)//2
        i = (m+offset) % n
        if nums[i] == target:
            return i
        if nums[i] < target:
            l = m+1
        else:
            r = m-1
    return -1


# B · 每轮判断有序半边   时间 O(log n) / 辅助空间 O(1)
# 至多有一个旋转断点，所以至少一半有序。先判断目标是否在有序半边的值域内，再决定舍弃哪边。
def solve_b(nums, target):
    l, r = 0, len(nums)-1
    while l <= r:
        m = (l+r)//2
        if nums[m] == target:
            return m
        if nums[l] <= nums[m]:
            if nums[l] <= target < nums[m]:
                r = m-1
            else:
                l = m+1
        else:
            if nums[m] < target <= nums[r]:
                l = m+1
            else:
                r = m-1
    return -1
