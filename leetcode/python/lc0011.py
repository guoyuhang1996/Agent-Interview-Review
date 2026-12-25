"""LC 11 · 盛最多水的容器 / 相向指针与贪心
https://leetcode.cn/problems/container-with-most-water/
两根竖线与横轴围成容器，求最大面积。至少两根，线高非负。
例子　[1,5,2,4] → 8。下标 1、3 的宽度是 2，短板高 4。
易错　宽度是 r−l，没有加 1。面积受较短一端限制。
追问　两端等高怎么办？移动任一端都安全，两端固定其一只会让宽度缩小且高度无法提高。"""




# A · 枚举左右端点   时间 O(n²) / 辅助空间 O(1)
# 计算所有可能的容器，用于小输入验证。每对端点只需要一次取小和乘法。
def solve_a(height):
    return max((j-i) * min(height[i], height[j])
               for i in range(len(height))
               for j in range(i+1, len(height)))


# B · 淘汰短板   时间 O(n) / 辅助空间 O(1)
# 从最大宽度开始。若左端较短，所有保留左端、把右端往左移的容器都不会更优，可以直接丢弃左端。
def solve_b(height):
    l, r = 0, len(height) - 1
    best = 0
    while l < r:
        best = max(best, (r-l) * min(height[l], height[r]))
        if height[l] <= height[r]:
            l += 1
        else:
            r -= 1
    return best
