"""LC 34 · 在排序数组中查找元素的第一个和最后一个位置 / 二分左右边界
https://leetcode.cn/problems/find-first-and-last-position-of-element-in-sorted-array/
在非递减数组中找目标值的首末下标，不存在返回 [−1,−1]。要求对数时间。
例子　[1,3,3,5], 3 → [1,2]。第一个大于 3 的位置是 3，末位置要减 1。
易错　找到了一个目标后向两侧线性扩展，在全相等数组上会退化。
追问　目标出现次数？右边界的后一位减去左边界即可。"""

from bisect import bisect_left, bisect_right


# A · 命中后继续找   时间 O(log n) / 辅助空间 O(1)
# 两次闭区间二分。每次命中都记住候选，第一次继续往左，第二次往右。
def solve_a(nums, target):
    def edge(first):
        l, r, ans = 0, len(nums)-1, -1
        while l <= r:
            mid = (l+r)//2
            if nums[mid] == target:
                ans = mid
            if nums[mid] > target or (first and nums[mid] == target):
                r = mid-1
            else:
                l = mid+1
        return ans
    return [edge(True), edge(False)]


# B · 下界和上界   时间 O(log n) / 辅助空间 O(1)
# bisect_left 找第一个 ≥ target，bisect_right 找第一个 > target。两个插入点相同说明没有命中。面试禁用库时手写 704 的下界模板。
def solve_b(nums, target):
    l = bisect_left(nums, target)
    r = bisect_right(nums, target)
    return [l, r-1] if l < r else [-1, -1]
