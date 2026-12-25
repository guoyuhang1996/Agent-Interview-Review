"""LC 704 · 二分查找 / 区间边界
https://leetcode.cn/problems/binary-search/
在严格递增数组中找到目标下标，不存在返回 −1。
例子　[1,4,9], 9 → 2。只剩最后一个元素时仍要检查。
易错　闭区间写 l≤r，半开区间写 l<r。不要混用更新规则。
追问　如何处理重复元素？找第一个大于等于目标的位置，再验证相等。"""




# A · 闭区间精确查找   时间 O(log n) / 辅助空间 O(1)
# 候选范围是 [l,r]。检查过 mid 且不相等，就把它明确排除。l 超过 r 表示无候选。
def solve_a(nums, target):
    l, r = 0, len(nums)-1
    while l <= r:
        mid = (l+r)//2
        if nums[mid] == target:
            return mid
        if nums[mid] < target:
            l = mid+1
        else:
            r = mid-1
    return -1


# B · 半开区间找下界   时间 O(log n) / 辅助空间 O(1)
# 维护 l 左边都小于目标，r 及右边都大于等于目标。相等时继续向左压缩，收敛处可能等于 n。
def solve_b(nums, target):
    l, r = 0, len(nums)
    while l < r:
        mid = (l+r)//2
        if nums[mid] < target:
            l = mid+1
        else:
            r = mid
    return l if l < len(nums) and nums[l] == target else -1
