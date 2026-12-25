"""LC 207 · 课程表 / 有向图判环
https://leetcode.cn/problems/course-schedule/
n 门课程编号从 0 开始。[a,b] 表示学 a 前必须先学 b。问能否修完全部课程。
例子　n=2，[[1,0],[0,1]] → False。两门课都没有可先学的机会。
易错　重复到达已完成节点不代表环。只有重返当前递归路径才代表环。
追问　要求输出选课顺序？记录出队次序，如果数量不足 n 就返回空列表。"""

from collections import deque


# A · 三色 DFS   时间 O(n+e) / 辅助空间 O(n+e)
# e 为先修关系数。0 未访问，1 在当前路径，2 已验证安全。再次遇到 1 说明可以沿依赖走回自身。长链在 Python 中优先用队列。
def solve_a(n, edges):
    graph = [[] for _ in range(n)]
    for a,b in edges:
        graph[b].append(a)
    color = [0]*n
    def safe(x):
        if color[x] != 0:
            return color[x] == 2
        color[x] = 1
        for y in graph[x]:
            if not safe(y):
                return False
        color[x] = 2
        return True
    return all(safe(i) for i in range(n))


# B · 入度拓扑排序   时间 O(n+e) / 辅助空间 O(n+e)
# 先处理入度为零的课。学完一门就替后续课程消去一条先修条件。若还有课且无课能选，剩余依赖中必有环。
def solve_b(n, edges):
    graph = [[] for _ in range(n)]
    degree = [0]*n
    for a,b in edges:
        graph[b].append(a)
        degree[a] += 1
    queue = deque(i for i in range(n) if degree[i] == 0)
    done = 0
    while queue:
        x = queue.popleft()
        done += 1
        for y in graph[x]:
            degree[y] -= 1
            if degree[y] == 0:
                queue.append(y)
    return done == n
