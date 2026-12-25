"""LC 76 · 最小覆盖子串 / 变长窗口计数
https://leetcode.cn/problems/minimum-window-substring/
找 s 中包含 t 所有字符及所需次数的最短连续片段。无解返回空串，等长取最左。
例子　BAAC, AAC → AAC。只出现一次 A 时还差一个。
易错　统计满足的字符种类时，只在跨过所需次数的瞬间改计数。
追问　和 438 有何区别？这里允许多余字符，长度不固定，覆盖后还要继续缩短。"""

from collections import Counter


# A · 按字符种类达标   时间 O(n+m) / 辅助空间 O(u)
# n、m 为两串长度，u 为 t 的不同字符数。每种字符达到要求时 formed 加一，缩到不够时减一。全部达标才收缩。
def solve_a(s, t):
    if not t:
        return ""
    want, have = Counter(t), Counter()
    l = formed = start = 0
    size = len(s)+1
    for r,c in enumerate(s):
        if c in want:
            have[c] += 1
            if have[c] == want[c]:
                formed += 1
        while formed == len(want):
            if r-l+1 < size:
                start, size = l, r-l+1
            old = s[l]
            if old in want:
                have[old] -= 1
                if have[old] < want[old]:
                    formed -= 1
            l += 1
    return s[start:start+size] if size <= len(s) else ''


# B · 按字符个数补缺   时间 O(n+m) / 辅助空间 O(u)
# missing 表示还缺多少个字符。入窗前有缺口才减，出窗后产生缺口才加。对重复字符也成立。只存最佳区间，最后再切片。
def solve_b(s, t):
    if not t:
        return ""
    need = Counter(t)
    missing = len(t)
    l = start = 0
    size = len(s)+1
    for r,c in enumerate(s):
        if c in need:
            if need[c] > 0:
                missing -= 1
            need[c] -= 1
        while missing == 0:
            if r-l+1 < size:
                start, size = l, r-l+1
            old = s[l]
            l += 1
            if old in need:
                need[old] += 1
                if need[old] > 0:
                    missing += 1
    return s[start:start+size] if size <= len(s) else ''
