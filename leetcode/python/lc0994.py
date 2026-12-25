"""LC 994 · 腐烂的橘子 / 多源最短距离
https://leetcode.cn/problems/rotting-oranges/
非空网格中 0 为空、1 新鲜、2 腐烂。每分钟同时感染四邻。求全部腐烂所需分钟，不可能返回 −1。
例子　[[2,1,1,1,2]] → 2。两端同时扩散，中间要等两分钟。
易错　刚感染的格子要到下一分钟才能传播。初始没有新鲜橘子返回 0。两法都改网格。
追问　每条边耗时不同且非负？改为多源 Dijkstra。"""

from collections import deque


# A · 按分钟模拟   时间 O((mn)²) 上界 / 辅助空间 O(mn)
# 每轮收集所有下一分钟会腐烂的格子，扫描结束后统一修改。没有新变化时检查是否仍有新鲜橘子。
def solve_a(grid):
    m,n = len(grid), len(grid[0])
    minutes = 0
    while True:
        change = []
        for x in range(m):
            for y in range(n):
                if grid[x][y] != 1:
                    continue
                for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                    if 0 <= a < m and 0 <= b < n and grid[a][b] == 2:
                        change.append((x,y))
                        break
        if not change:
            return -1 if any(1 in row for row in grid) else minutes
        for i,j in change:
            grid[i][j] = 2
        minutes += 1


# B · 多源 BFS   时间 O(mn) / 辅助空间 O(mn)
# 所有初始腐烂点一起入队，时间为 0。每个格子首次入队时的时间就是到最近源的距离。最后检查剩余新鲜数。
def solve_b(grid):
    m,n = len(grid), len(grid[0])
    queue = deque((i,j,0) for i in range(m) for j in range(n) if grid[i][j] == 2)
    fresh = sum(row.count(1) for row in grid)
    t = 0
    while queue:
        x,y,t = queue.popleft()
        for a,b in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if 0 <= a < m and 0 <= b < n and grid[a][b] == 1:
                grid[a][b] = 2
                fresh -= 1
                queue.append((a,b,t+1))
    return -1 if fresh else t
