"""LC 200 · 岛屿数量 / 网格连通块
https://leetcode.cn/problems/number-of-islands/
非空字符网格中，1 是陆地，0 是水，只有上下左右相连。统计岛屿数。
例子　两行 10、01 → 2。两个 1 只有对角接触。
易错　这里用字符而非整数。两种解法都会改网格，需要保留输入时先逐行复制。
追问　怎样求最大面积？每次弹出格子时累加本轮面积，最后取最大值。"""

from collections import deque


# A · 栈做深度优先   时间 O(mn) / 辅助空间 O(mn)
# 扫描到未访问的陆地，就发现一座新岛。入栈时立即改成水，沿未访问邻居向深处走，整座岛只计一次。
def solve_a(grid):
    m,n = len(grid), len(grid[0])
    count = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] != '1':
                continue
            count += 1
            grid[i][j] = '0'
            stack = [(i,j)]
            while stack:
                x,y = stack.pop()
                for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b] == '1':
                        grid[a][b] = '0'
                        stack.append((a,b))
    return count


# B · 队列做广度优先   时间 O(mn) / 辅助空间 O(mn)
# 队列从起点向四周逐层扩散。入队就标记，避免相邻格子重复添加。需要进一步求最少步数时更好扩展。
def solve_b(grid):
    m,n = len(grid), len(grid[0])
    count = 0
    for i in range(m):
        for j in range(n):
            if grid[i][j] != '1':
                continue
            count += 1
            grid[i][j] = '0'
            queue = deque([(i,j)])
            while queue:
                x,y = queue.popleft()
                for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b] == '1':
                        grid[a][b] = '0'
                        queue.append((a,b))
    return count
