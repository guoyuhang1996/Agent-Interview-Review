"""LC 19 · 删除链表的倒数第 N 个结点 / 固定间距指针
https://leetcode.cn/problems/remove-nth-node-from-end-of-list/
链长 L，保证 1≤n≤L。删除倒数第 n 个节点，返回可能变化的新头。
例子　1→2→3，n=3 → 2→3。删除的是头节点，其前驱就是哨兵。
易错　快慢都从哨兵出发，快先走 n 步时，循环条件用 fast.next。
追问　不加哨兵怎么办？必须额外处理删除头节点的情况。"""

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 先数长度   时间 O(L) / 辅助空间 O(1)
# 从哨兵走 L−n 步，正好落在待删节点的前驱，跳过下一个节点。
def solve_a(head, n):
    length, cur = 0, head
    while cur:
        length += 1
        cur = cur.next
    dummy = prev = ListNode(0, head)
    for _ in range(length-n):
        prev = prev.next
    prev.next = prev.next.next
    return dummy.next


# B · 保持 n 步间距   时间 O(L) / 辅助空间 O(1)
# 让快指针领先 n 个节点，然后一起走。快指针到最后一个节点时，慢指针离末尾还有 n 条边，正是目标前驱。
def solve_b(head, n):
    dummy = slow = fast = ListNode(0, head)
    for _ in range(n):
        fast = fast.next
    while fast.next:
        slow, fast = slow.next, fast.next
    slow.next = slow.next.next
    return dummy.next
