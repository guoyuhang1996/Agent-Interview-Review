"""LC 79 · 单词搜索 / 网格路径回溯
https://leetcode.cn/problems/word-search/
在非空字符网格里从任意格出发，四邻移动拼出非空单词。同一条路径不能重复用同一个格子。
例子　两行 AB、CD，ABD 可行，ABA 不行，第二个 A 不能回到原格。
易错　访问标记只对当前路径有效。提前返回成功时也要还原输入。
追问　如何剪枝？先比较字符数量；网格为无向邻接，可以从出现更少的一端开始搜索。"""

from collections import Counter


# A · 路径集合   时间 O(mn·3ᴸ) 上界 / 辅助空间 O(L)
# L 为单词长。第一步最多四个邻居，此后至少不能原路返回。只把当前路径放入集合，回退时释放，允许其他分支重用。
def solve_a(board, word):
    m,n = len(board),len(board[0])
    used = set()
    def dfs(i,j,k):
        if not (0 <= i < m and 0 <= j < n) or (i,j) in used:
            return False
        if board[i][j] != word[k]:
            return False
        if k+1 == len(word):
            return True
        used.add((i,j))
        found = any(dfs(x,y,k+1) for x,y in
                    ((i-1,j),(i+1,j),(i,j-1),(i,j+1)))
        used.remove((i,j))
        return found
    return any(dfs(i,j,0) for i in range(m) for j in range(n))


# B · 原地标记与剪枝   时间 O(mn·3ᴸ+L) 上界 / 辅助空间 O(L+u)
# u 为网格不同字符数。数量不足直接失败。用 None 标记已用格子，减少集合操作。无论后续成功与否，返回之前都恢复该格。
def solve_b(board, word):
    m,n = len(board),len(board[0])
    freq = Counter(c for row in board for c in row)
    if Counter(word) - freq:
        return False
    if freq[word[0]] > freq[word[-1]]:
        word = word[::-1]
    def dfs(i,j,k):
        if not (0 <= i < m and 0 <= j < n) or board[i][j] != word[k]:
            return False
        if k == len(word)-1:
            return True
        old,board[i][j] = board[i][j],None
        ok = (dfs(i-1,j,k+1) or dfs(i+1,j,k+1)
              or dfs(i,j-1,k+1) or dfs(i,j+1,k+1))
        board[i][j] = old
        return ok
    return any(dfs(i,j,0) for i in range(m) for j in range(n))
