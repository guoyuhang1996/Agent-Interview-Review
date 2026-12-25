"""LC 15 · 三数之和 / 固定一维再降维
https://leetcode.cn/problems/3sum/
找和为 0 的所有三元组，下标各异，按数值去重。
例子　[-1,0,1,2,-1] → [[-1,-1,2],[-1,0,1]]。固定 −1 后，另两数之和为 1。
易错　固定元素和移动指针都要去重。[0,0,0,0] 只能输出一组。
追问　推广到四数之和？排序后固定两层，再做双指针，时间 O(n³)。"""




# A · 固定一个数再查表   时间 O(n²) / 辅助空间 O(n+z)
# 对每个固定的 x，在后缀里做两数之和。用有序三元组作为集合键去重。z 为答案组数，集合额外保存了它们。
def solve_a(nums):
    ans = set()
    for i, x in enumerate(nums):
        seen = set()
        for y in nums[i + 1:]:
            z = -x - y
            if z in seen:
                ans.add(tuple(sorted((x, y, z))))
            seen.add(y)
    return [list(t) for t in ans]


# B · 排序加相向指针   时间 O(n²) / 辅助空间 O(n)
# 固定最小值，在有序后缀里夹逼。和太小时，当前左值搭配最大的右值都不够，故可排除左值。和太大时对称处理。
def solve_b(nums):
    a = sorted(nums)
    ans = []
    for i, x in enumerate(a):
        if x > 0:
            break
        if i and x == a[i - 1]:
            continue
        l, r = i + 1, len(a) - 1
        while l < r:
            s = x + a[l] + a[r]
            if s < 0:
                l += 1
            elif s > 0:
                r -= 1
            else:
                ans.append([x, a[l], a[r]])
                l += 1
                r -= 1
                while l < r and a[l] == a[l - 1]:
                    l += 1
                while l < r and a[r] == a[r + 1]:
                    r -= 1
    return ans
