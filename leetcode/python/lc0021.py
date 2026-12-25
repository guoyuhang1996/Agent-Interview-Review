"""LC 21 · 合并两个有序链表 / 归并与哨兵
https://leetcode.cn/problems/merge-two-sorted-lists/
两条独立的非递减单链表，复用节点拼成一条有序链。
例子　1→4 与 2→3 合并为 1→2→3→4。第二条耗尽后直接接上 4。
易错　返回 dummy.next。某条链为空时直接接上另一条剩余部分。
追问　合并 k 条时可两两归并或用堆，见第 23 题。"""

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 递归挑小头   时间 O(m+n) / 辅助空间 O(m+n)
# m、n 为两条链长度。较小的头就是全局最小节点，递归处理剩余问题，将结果接在它后面。
def solve_a(a, b):
    if not a or not b:
        return a or b
    if a.val > b.val:
        a, b = b, a
    a.next = solve_a(a.next, b)
    return a


# B · 哨兵和尾指针   时间 O(m+n) / 辅助空间 O(1)
# 哨兵避免单独处理第一个节点。tail 始终指向已合并部分的末端，每次接上两个头中较小的那个。
def solve_b(a, b):
    dummy = tail = ListNode(0)
    while a and b:
        if a.val <= b.val:
            tail.next, a = a, a.next
        else:
            tail.next, b = b, b.next
        tail = tail.next
    tail.next = a or b
    return dummy.next
