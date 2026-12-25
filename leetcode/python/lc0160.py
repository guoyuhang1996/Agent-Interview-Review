"""LC 160 · 相交链表 / 路径长度对齐
https://leetcode.cn/problems/intersection-of-two-linked-lists/
给两条无环链表，返回第一个共享节点或 None，不能破坏链表。
例子　A 为 a→c→d，B 为 b→e→c→d，共用 c、d，答案为节点 c。
易错　两条不同链的尾值相同不代表相交。换头时要让指针经过 None。
追问　为什么会同时到达？两者走过对方的独有前缀后总长度相等，无交点时同时到 None。"""

class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 一条存表，另一条查   时间 O(m+n) / 辅助空间 O(m)
# 把第一条的全部节点放进集合，从第二条的起点向后找，第一个命中就是共享后缀的入口。
def solve_a(a, b):
    seen = set()
    while a:
        seen.add(a)
        a = a.next
    while b and b not in seen:
        b = b.next
    return b


# B · 走完换头   时间 O(m+n) / 辅助空间 O(1)
# 让两个指针分别走 A 接 B 和 B 接 A，消除初始长度差。两者身份相同就结束，空节点也算相同。
def solve_b(a, b):
    p, q = a, b
    while p is not q:
        p = p.next if p else b
        q = q.next if q else a
    return p
