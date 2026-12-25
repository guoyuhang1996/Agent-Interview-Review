"""LC 98 · 验证二叉搜索树 / 祖先约束
https://leetcode.cn/problems/validate-binary-search-tree/
要求每个节点的全部左后代严格小于它，全部右后代严格大于它。
例子　[5,1,7,null,null,4,8] → False。4 小于 7，却破坏了根 5 的右子树约束。
易错　只比较父子会漏掉跨层违规。重复值不合法。
追问　如何支持极深树？用显式栈中序遍历，每次只记上一个值。"""

from math import inf
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


# A · 向下传开区间   时间 O(n) / 辅助空间 O(h)
# 进入左子树时收紧上界，进入右子树时收紧下界。剩余边界仍然来自更早的祖先。
def solve_a(root):
    def valid(p, low, high):
        if not p:
            return True
        return (low < p.val < high
                and valid(p.left, low, p.val)
                and valid(p.right, p.val, high))
    return valid(root, -inf, inf)


# B · 中序严格递增   时间 O(n) / 辅助空间 O(h)
# 中序依次访问左、根、右。合法时整个序列严格递增，反过来严格递增也确保每个节点两侧都满足约束。
def solve_b(root):
    stack, prev = [], -inf
    while stack or root:
        while root:
            stack.append(root)
            root = root.left
        root = stack.pop()
        if root.val <= prev:
            return False
        prev = root.val
        root = root.right
    return True
