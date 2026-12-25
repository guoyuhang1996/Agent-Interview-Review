"""LC 206 · 反转链表 / 指针反向
https://leetcode.cn/problems/reverse-linked-list/
反转单链表，返回新头。可以修改原节点的 next。
例子　1→2→3 变成 3→2→1。处理 1 时先保存 2，才能继续走。
易错　一旦改写 next，原后继就找不到了。递归法别忘了断开旧边。
追问　链表很长时优先迭代，避免 Python 递归深度限制。"""

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 递归翻转后缀   时间 O(n) / 辅助空间 O(n)
# 假设后面的链已经翻好，此时旧第二个节点是后缀的尾。把它接到旧头，再将旧头封尾。适合练递归返回值。
def solve_a(head):
    if not head or not head.next:
        return head
    new_head = solve_a(head.next)
    head.next.next = head
    head.next = None
    return new_head


# B · 三指针迭代   时间 O(n) / 辅助空间 O(1)
# prev 指向已经翻好的前缀，head 指向未处理段。每次取下未处理段的第一个节点，放到前缀最前面。
def solve_b(head):
    prev = None
    while head:
        nxt = head.next
        head.next = prev
        prev, head = head, nxt
    return prev
