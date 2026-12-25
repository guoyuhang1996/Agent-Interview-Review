"""LC 69 · x 的平方根 / 对答案二分
https://leetcode.cn/problems/sqrtx/
非负整数 x，返回平方根向下取整，不用现成开方函数。
例子　8 → 2，因为 2² ≤ 8 < 3²。
易错　验证 0 和 1。定长整型语言中可用 mid ≤ x // mid 防止平方溢出，先处理 mid=0。
追问　如何证明取整正确？验证 r² ≤ x < (r+1)²。"""




# A · 整数牛顿迭代   时间 O(log(x+2)) 上界 / 辅助空间 O(1)
# 从上界 x 开始，把过大的 r 和偏小的 x/r 取整数平均。只在 r²>x 时更新，保证 0 不会作为除数。
def solve_a(x):
    r = x
    while r*r > x:
        r = (r + x//r)//2
    return r


# B · 找最后一个可行值   时间 O(log(x+2)) / 辅助空间 O(1)
# 0 一定可行，x+1 一定不可行。维持左右端的真假属性，当两端相邻时左端就是答案。
def solve_b(x):
    l, r = 0, x+1
    while l+1 < r:
        m = (l+r)//2
        if m*m <= x:
            l = m
        else:
            r = m
    return l
