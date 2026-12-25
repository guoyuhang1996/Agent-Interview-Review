"""LC 23 · 合并 K 个升序链表 / 多路归并
https://leetcode.cn/problems/merge-k-sorted-lists/
把 k 条互相独立的有序链表合为一条有序链表。允许空链，复用原节点。
例子　[1→4,1→3,2] → 1→1→2→3→4。两个 1 同时入堆需要平局规则。
易错　堆项不能只放 (值,节点)，值相同时 Python 会尝试比较节点。
追问　数据来自多路有序流且只要前 N 条？用堆弹 N 次就停，不必处理剩余记录。"""

from heapq import heappush, heappop, heapify
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


# A · 两两归并   时间 O(k+N log(k+1)) / 辅助空间 O(k)
# N 是总节点数。成对套用第 21 题，每轮链表数约减半，各节点在一轮最多被处理一次。适合离线合并。
def solve_a(lists):
    def merge(a,b):
        head = tail = ListNode(0)
        while a and b:
            if a.val > b.val:
                a,b = b,a
            tail.next = a
            tail,a = a,a.next
        tail.next = a or b
        return head.next
    while len(lists) > 1:
        lists = [merge(lists[i], lists[i+1] if i+1 < len(lists) else None)
                 for i in range(0,len(lists),2)]
    return lists[0] if lists else None


# B · 最小堆维护各路头部   时间 O(k+N log(k+1)) / 辅助空间 O(k)
# 所有未输出元素里，最小者一定是某条链的头。弹出后只补这一条链的后继，每路最多一个节点在堆里，路号可打破平局。
def solve_b(lists):
    heap = [(p.val,i,p) for i,p in enumerate(lists) if p]
    heapify(heap)
    dummy = tail = ListNode(0)
    while heap:
        _,i,p = heappop(heap)
        tail.next = p
        tail = p
        if p.next:
            heappush(heap, (p.next.val,i,p.next))
    return dummy.next
