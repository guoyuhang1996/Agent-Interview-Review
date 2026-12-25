"""LC 1 · 两数之和 / 哈希查补数
https://leetcode.cn/problems/two-sum/
无序数组里找两个不同下标，使两数之和等于目标值。恰有一组答案。
例子　[3, 3], 6 → [0, 1]。第二个 3 来时，第一个 3 已在表里。
易错　先查再存。先存会让当前元素和自己配对。
追问　数组已有序？用左右指针，小了挪左边，大了挪右边，额外空间 O(1)。"""




# A · 枚举数对   时间 O(n²) / 辅助空间 O(1)
# 固定左端，只看它右侧。每个无序数对恰好试一次，适合先交代基线。
def solve_a(nums, target):
    for i, x in enumerate(nums):
        for j in range(i + 1, len(nums)):
            if x + nums[j] == target:
                return [i, j]


# B · 一次遍历哈希表   时间 O(n) / 辅助空间 O(n)
# 把求和改成查找 target − x。表里只保留已读元素及其下标，这就自动保证下标不同。
def solve_b(nums, target):
    seen = {}
    for i, x in enumerate(nums):
        if target - x in seen:
            return [seen[target - x], i]
        seen[x] = i
