"""LC 226 · 翻转二叉树 / 递归交换子树
https://leetcode.cn/problems/invert-binary-tree/
原地交换每个节点的左右子树，返回根。
例子　[1,2,3,4] → [1,3,2,null,null,null,4]。4 从左左变成右右。
易错　先保存两个旧孩子或用同时赋值。先改 left 再读 left 会丢掉一棵子树。
追问　要求保留原树？每次新建节点，左接右子树的镜像，右接左子树的镜像。"""

class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# A · 递归构造镜像   时间 O(n) / 辅助空间 O(h)
# 空树仍为空。翻好的右子树放到左边，翻好的左子树放到右边。Python 同时赋值先计算右侧。
def solve_a(root):
    if root:
        root.left, root.right = solve_a(root.right), solve_a(root.left)
    return root


# B · 显式栈遍历   时间 O(n) / 辅助空间 O(h)
# 每个节点只需做一次局部交换。先交换，再把两个孩子压栈继续处理，适合很深的树。
def solve_b(root):
    stack = [root] if root else []
    while stack:
        node = stack.pop()
        node.left, node.right = node.right, node.left
        if node.left:
            stack.append(node.left)
        if node.right:
            stack.append(node.right)
    return root
