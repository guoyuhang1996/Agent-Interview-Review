"""LC 104 · 二叉树的最大深度 / 递归返回高度
https://leetcode.cn/problems/maximum-depth-of-binary-tree/
按节点个数计算根到最深叶子的路径长度，空树深度 0。
例子　[1,2,3,null,4] → 3，路径 1→2→4。
易错　根节点单独成树时深度是 1。
追问　退化成链选哪种？层序队列最多一个节点，递归可能超深。"""

from collections import deque
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# A · 后序递归   时间 O(n) / 辅助空间 O(h)
# 空树返回 0。根到叶子的最长路径只能选一个方向，因此用较高子树的高度加 1。h 是树高。
def solve_a(root):
    if not root:
        return 0
    return 1 + max(solve_a(root.left), solve_a(root.right))


# B · 按层计数   时间 O(n) / 辅助空间 O(w)
# 每轮消费当前层的全部节点，队列接收下一层。轮数就是最大深度，w 表示最大层宽。
def solve_b(root):
    queue = deque([root] if root else [])
    depth = 0
    while queue:
        depth += 1
        for _ in range(len(queue)):
            node = queue.popleft()
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
    return depth
