"""LC 146 · LRU 缓存 / 哈希表与双向链表
https://leetcode.cn/problems/lru-cache/
实现正容量缓存。get 命中返回值并刷新最近使用顺序，未命中返回 −1。put 新增或更新，超容量淘汰最久未使用项。
例子　容量 2，写 1、2，读 1，再写 3。此时被淘汰的是 2，读 2 得 −1。
易错　更新已有键也算一次使用。淘汰时同时删掉字典记录和链表节点。
追问　为什么用双向链表？拿到节点即可在常数时间断开前后两条边，再接到末尾。"""

from collections import OrderedDict


# A · OrderedDict   时间 平均每次 O(1) / 辅助空间 O(c)
# c 是容量。最左边最旧，命中或更新后移动到右端，超容量从左端弹出。允许标准库时优先用。
class LRUCacheA:
    def __init__(self, capacity):
        self.cap = capacity
        self.data = OrderedDict()

    def get(self, key):
        if key not in self.data:
            return -1
        self.data.move_to_end(key)
        return self.data[key]

    def put(self, key, value):
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.cap:
            self.data.popitem(last=False)


# B · 手写双向链表   时间 平均每次 O(1) / 辅助空间 O(c)
# 字典定位节点，双向链表保存顺序。左右哨兵之间左旧右新，操作只需摘下、追加两种。先画出四条连接再动手写。
class Node:
    def __init__(self, key=None, value=None):
        self.key, self.value = key, value
        self.prev = self.next = None

class LRUCacheB:
    def __init__(self, capacity):
        self.cap = capacity
        self.data = {}
        self.left, self.right = Node(), Node()
        self.left.next, self.right.prev = self.right, self.left

    def remove(self, p):
        p.prev.next = p.next
        p.next.prev = p.prev

    def append(self, p):
        last = self.right.prev
        p.prev, p.next = last, self.right
        last.next = self.right.prev = p

    def get(self, key):
        if key not in self.data:
            return -1
        p = self.data[key]
        self.remove(p)
        self.append(p)
        return p.value

    def put(self, key, value):
        if key in self.data:
            self.remove(self.data[key])
        p = Node(key, value)
        self.data[key] = p
        self.append(p)
        if len(self.data) > self.cap:
            old = self.left.next
            self.remove(old)
            del self.data[old.key]
