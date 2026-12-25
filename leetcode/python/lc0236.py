"""LC 236 · 二叉树的最近公共祖先 / 后序汇合
https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/
给普通二叉树和树中两个不同节点 p、q，返回离它们最近的共同祖先。节点可以是自己的祖先。
例子　树 [3,5,1,6,2]，p=5、q=2 → 节点 5。
易错　若目标可能不存在，直接命中就返回的递归法会误判，应先核对两者存在或统计命中数。
追问　多次查询固定树？可预处理父节点倍增表，用 O(log n) 时间回答一次。"""

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# A · 父指针表   时间 O(n) / 辅助空间 O(n)
# 先为各节点记录父亲。把 p 到根的路径放进集合，从 q 往上碰到的第一个集合成员就是最近公共祖先。
def solve_a(root, p, q):
    parent = {root: None}
    stack = [root]
    while p not in parent or q not in parent:
        node = stack.pop()
        for child in (node.left, node.right):
            if child:
                parent[child] = node
                stack.append(child)
    ancestors = set()
    while p:
        ancestors.add(p)
        p = parent[p]
    while q not in ancestors:
        q = parent[q]
    return q


# B · 后序返回候选   时间 O(n) / 辅助空间 O(h)
# 遇到目标就上报。左右都上报时，当前节点是首次汇合点。仅一侧有结果就传上去，它可能已经是答案。
def solve_b(root, p, q):
    if not root or root is p or root is q:
        return root
    left = solve_b(root.left, p, q)
    right = solve_b(root.right, p, q)
    if left and right:
        return root
    return left or right
