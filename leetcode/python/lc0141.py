"""LC 141 · 环形链表 / 快慢指针
https://leetcode.cn/problems/linked-list-cycle/
判断沿着 next 是否会回到已经访问过的节点。
例子　节点 a→b→c→b 有环，a 和 b 即使值相同也仍是两个节点。
易错　判断节点身份用 is。快指针走两步前先检查 fast 和 fast.next。
追问　找环入口？相遇后让一指针回到头，另一留在相遇点，同速前进直到再次相遇。"""

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 记录访问过的节点   时间 O(n) / 辅助空间 O(n)
# 见过同一个节点就说明后面的路径会循环。这里节点按对象身份哈希。
def solve_a(head):
    seen = set()
    while head:
        if head in seen:
            return True
        seen.add(head)
        head = head.next
    return False


# B · Floyd 判环   时间 O(n) / 辅助空间 O(1)
# 快指针每轮多走一步。两者都进入环后，快指针每轮相对前进一格，至多一圈就追上。无环时快指针先到空。
def solve_b(head):
    slow = fast = head
    while fast and fast.next:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
