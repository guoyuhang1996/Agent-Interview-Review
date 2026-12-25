"""LC 295 · 数据流的中位数 / 双堆平衡
https://leetcode.cn/problems/find-median-from-data-stream/
依次加入整数，在已有数据非空时随时查询中位数。偶数个时取中间两个的平均。
例子　依次加 5、1、3，中位数依次为 5、3、3。
易错　小的一半用大顶堆，Python 用负数模拟。取堆顶时记得还原符号。
追问　若所有数字都在 0 到 100？维护 101 个桶，按累计次数定位中间名次。"""

from bisect import insort
from heapq import heappush, heappop


# A · 有序数组插入   时间 插入 O(n)，查询 O(1) / 辅助空间 O(n)
# 二分找插入点只需对数时间，列表搬移仍需线性时间。查询直接取两个中间位置，奇数时这两个位置相同。
class MedianFinderA:
    def __init__(self):
        self.a = []

    def addNum(self, num):
        insort(self.a, num)

    def findMedian(self):
        n = len(self.a)
        return (self.a[(n-1)//2] + self.a[n//2]) / 2


# B · 双堆维护两半   时间 插入 O(log(n+1))，查询 O(1) / 辅助空间 O(n)
# low 全部不大于 high。先把 low 的最大值交给 high，再让 low 数量等于 high 或多一个。中间位置就在两个堆顶。
class MedianFinderB:
    def __init__(self):
        self.low, self.high = [], []

    def addNum(self, num):
        heappush(self.low, -num)
        heappush(self.high, -heappop(self.low))
        if len(self.high) > len(self.low):
            heappush(self.low, -heappop(self.high))

    def findMedian(self):
        if len(self.low) > len(self.high):
            return -self.low[0]
        return (self.high[0] - self.low[0]) / 2
