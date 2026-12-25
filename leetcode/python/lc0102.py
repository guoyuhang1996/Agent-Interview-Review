"""LC 102 · 二叉树的层序遍历 / 逐层收集
https://leetcode.cn/problems/binary-tree-level-order-traversal/
按从上到下、每层从左到右的顺序，返回二维数组。
例子　[1,2,3,null,4] → [[1],[2,3],[4]]。
易错　每轮开始时先确定这一层有多少个节点，避免把新入队的孩子也处理掉。
追问　要锯齿顺序？奇数层收完后反转该层，仍是线性时间。"""

from collections import deque
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# A · DFS 按深度分桶   时间 O(n) / 辅助空间 O(h)
# 每次进入新深度就创建一行。先左后右的访问顺序保证同层按从左到右写入。
def solve_a(root):
    ans = []
    def visit(node, depth):
        if not node:
            return
        if len(ans) == depth:
            ans.append([])
        ans[depth].append(node.val)
        visit(node.left, depth+1)
        visit(node.right, depth+1)
    visit(root, 0)
    return ans


# B · 队列分层 BFS   时间 O(n) / 辅助空间 O(w)
# 队首是当前最浅节点。截取当前队列长度，恰好处理一层，期间按左右顺序追加孩子。
def solve_b(root):
    ans = []
    queue = deque([root] if root else [])
    while queue:
        row = []
        for _ in range(len(queue)):
            p = queue.popleft()
            row.append(p.val)
            if p.left:
                queue.append(p.left)
            if p.right:
                queue.append(p.right)
        ans.append(row)
    return ans
