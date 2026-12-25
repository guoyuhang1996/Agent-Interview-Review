"""LC 139 · 单词拆分 / 前缀可达性
https://leetcode.cn/problems/word-break/
给字符串和非空单词组成的词典，词可重复使用，问能否完整拼出字符串。
例子　cars，词典 [car,ca,rs] → True。先选 car 会失败，但 ca 加 rs 可行。
易错　不能贪心只取最长前缀。空前缀可达，dp[0] 为真。
追问　需要列出所有拆法？记录每个可达位置的全部前驱，再向前回溯，输出可能指数增长。"""




# A · 前缀布尔表   时间 O(S+nL²) / 辅助空间 O(n+k+L)
# n 为串长，k 为词数，S 为词典总字符数，L 为最长词长。枚举最后一个词的起点，只要前缀可拆且后缀在词表中就成功。Python 的切片和哈希要计入成本。
def solve_a(s, words):
    vocab = set(words)
    limit = max(map(len,vocab), default=0)
    dp = [True]+[False]*len(s)
    for end in range(1,len(s)+1):
        for start in range(max(0,end-limit),end):
            if dp[start] and s[start:end] in vocab:
                dp[end] = True
                break
    return dp[-1]


# B · 字典树向前匹配   时间 O(S+nL+n) / 辅助空间 O(S+n)
# 把单词共享的前缀存进一棵树。从每个可达位置向后逐字符走，断边立刻停，遇到单词末端就标记新位置可达。避免反复切片。
def solve_b(s, words):
    root = {}
    for word in words:
        node = root
        for c in word:
            node = node.setdefault(c,{})
        node[None] = True
    ok = [True]+[False]*len(s)
    for i in range(len(s)):
        if not ok[i]:
            continue
        node = root
        for j in range(i,len(s)):
            if s[j] not in node:
                break
            node = node[s[j]]
            if None in node:
                ok[j+1] = True
    return ok[-1]
