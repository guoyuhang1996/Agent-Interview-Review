"""LC 49 · 字母异位词分组 / 哈希分组
https://leetcode.cn/problems/group-anagrams/
把只含小写英文字母的单词分组，同组单词的每个字母出现次数都相同。
例子　["eat","tea","hi"] → [["eat","tea"],["hi"]]，前两个词排序后都是 aet。
易错　用集合当键会丢掉重复次数，例如 aab 和 abb。
追问　字符集很大且稀疏？短词优先用排序键，避免为每个词分配大数组。"""

from collections import defaultdict


# A · 排序签名   时间 O(nk log(k+1)+n) / 辅助空间 O(n(k+1))
# n 为单词数，k 为最大词长。两个词排序后的字符串相等，当且仅当它们的每个字符数量相同。短词时实现很简洁。
def solve_a(words):
    groups = defaultdict(list)
    for s in words:
        groups["".join(sorted(s))].append(s)
    return list(groups.values())


# B · 频次元组   时间 O(n(k+26)) / 辅助空间 O(26n)
# 用长度 26 的向量表示一个词，按位计数。转成不可变元组才能当字典键。长词省去排序。
def solve_b(words):
    groups = defaultdict(list)
    for s in words:
        counts = [0] * 26
        for c in s:
            counts[ord(c) - ord('a')] += 1
        groups[tuple(counts)].append(s)
    return list(groups.values())
