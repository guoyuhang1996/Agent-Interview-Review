"""LC 322 · 零钱兑换 / 完全背包求最少
https://leetcode.cn/problems/coin-change/
正整数面额，每种能无限用。凑成金额 A 最少用几枚？无解返回 −1。
例子　[1,3,4], 6 → 2。贪心先取 4 要三枚，3+3 只要两枚。
易错　0 元需要 0 枚，其他金额初始都不可达。不要把不可达项初始化成 0。
追问　每种硬币只能用一次？硬币在外层，金额在内层从大到小更新，避免同轮重复用。"""

from collections import deque
from math import inf


# A · 金额图 BFS   时间 O(kA+k) / 辅助空间 O(A+1)
# 把金额当节点，每加一枚就是走一条边。每条边代价都是 1，首次到达目标的层数就是最少枚数。k 是面额个数。
def solve_a(coins, amount):
    queue = deque([(0,0)])
    seen = {0}
    while queue:
        total, steps = queue.popleft()
        if total == amount:
            return steps
        for c in coins:
            nxt = total+c
            if nxt <= amount and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, steps+1))
    return -1


# B · 枚举最后一枚   时间 O(kA+1) / 辅助空间 O(A+1)
# dp[s] 为凑出 s 的最少枚数。若最后一枚是 c，就需要 dp[s−c]+1 枚。金额从小到大，较小的状态已经确定。
def solve_b(coins, amount):
    dp = [0] + [inf]*amount
    for s in range(1,amount+1):
        for c in coins:
            if c <= s:
                dp[s] = min(dp[s], dp[s-c]+1)
    return dp[amount] if dp[amount] != inf else -1
