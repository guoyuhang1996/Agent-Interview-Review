"""LC 3 · 无重复字符的最长子串 / 最长合法窗口
https://leetcode.cn/problems/longest-substring-without-repeating-characters/
给定字符串，找没有重复字符的最长连续片段长度。
例子　abba → 2。第二个 b 使左端跳到 2，最后的 a 在窗口外，不应回退。
易错　更新 left 时要取 max，否则会重新引入已经移出的字符。
追问　要返回子串？只记录最佳起点与长度，结束后切一次片。"""




# A · 集合逐个缩窗   时间 O(n) / 辅助空间 O(u)
# u 是不同字符数。窗口始终无重复。新字符已经在窗口内时，逐个移除左端直到旧字符消失。每个字符最多进出各一次。
def solve_a(s):
    seen = set()
    left = best = 0
    for right, c in enumerate(s):
        while c in seen:
            seen.remove(s[left])
            left += 1
        seen.add(c)
        best = max(best, right-left+1)
    return best


# B · 上次位置直接跳   时间 O(n) / 辅助空间 O(u)
# 记录字符最近出现的下标。新窗口必须从旧位置之后开始，同时不能越过当前左端往回走。
def solve_b(s):
    last = {}
    left = best = 0
    for right, c in enumerate(s):
        left = max(left, last.get(c, -1)+1)
        last[c] = right
        best = max(best, right-left+1)
    return best
