"""LC 283 · 移动零 / 同向双指针
https://leetcode.cn/problems/move-zeroes/
在原数组里把零移到末尾，非零元素保持相对顺序。
例子　[0,3,0,2] → [3,2,0,0]。写指针最后停在 2。
易错　必须修改原数组，函数返回 None。局部变量重新赋值不会改变调用者的数组。
追问　零很少时怎么少写？交换前先判断读写位置是否相同。"""




# A · 压紧后补零   时间 O(n) / 辅助空间 O(1)
# 写指针 w 表示已收集的非零个数。写入位置从不超过读取位置，所以不会覆盖未来数据。最后清空剩余区域。
def solve_a(nums):
    w = 0
    for x in nums:
        if x != 0:
            nums[w] = x
            w += 1
    for i in range(w, len(nums)):
        nums[i] = 0


# B · 遇非零就交换   时间 O(n) / 辅助空间 O(1)
# 写指针与读指针之间都是零。遇到非零时，把最前面的零换到当前读位置，非零区就扩大一格。
def solve_b(nums):
    w = 0
    for r in range(len(nums)):
        if nums[r] != 0:
            if w != r:
                nums[w], nums[r] = nums[r], nums[w]
            w += 1
