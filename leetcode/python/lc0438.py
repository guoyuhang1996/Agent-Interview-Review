"""LC 438 · 找到字符串中所有字母异位词 / 固定长度窗口
https://leetcode.cn/problems/find-all-anagrams-in-a-string/
给定小写字符串 s 和非空 p，返回 s 中所有重排后等于 p 的连续片段起点。
例子　abab, ab → [0,1,2]。窗口长 2，允许重叠。
易错　加入新字符后只移除下标 r−m 处的旧字符。窗口满了才能记录。
追问　字符集很大时，怎样避免反复比较整张表？按缺少的字符总数判断。"""

from collections import Counter


# A · 比较频次数组   时间 O(26n+m) / 辅助空间 O(26)
# n、m 是 s、p 长度。滑动时只改入窗与出窗两个计数，再比较 26 个位置。固定小字符集下很直观。
def solve_a(s, p):
    m = len(p)
    want, have = [0]*26, [0]*26
    ans = []
    for c in p:
        want[ord(c)-97] += 1
    for r,c in enumerate(s):
        have[ord(c)-97] += 1
        if r >= m:
            have[ord(s[r-m])-97] -= 1
        if r+1 >= m and have == want:
            ans.append(r+1-m)
    return ans


# B · 维护缺口总量   时间 O(n+m) / 辅助空间 O(u)
# need 允许为负，表示该字符多了。只有补上真实缺口时 missing 才减小。窗口长度固定为 m，缺口为零就意味着完全相等。u 是两串不同字符数。
def solve_b(s, p):
    need = Counter(p)
    missing = m = len(p)
    ans = []
    for r,c in enumerate(s):
        if need[c] > 0:
            missing -= 1
        need[c] -= 1
        if r >= m:
            old = s[r-m]
            need[old] += 1
            if need[old] > 0:
                missing += 1
        if missing == 0:
            ans.append(r-m+1)
    return ans
