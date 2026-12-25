"""LC 347 · 前 K 个高频元素 / 频数排序与桶
https://leetcode.cn/problems/top-k-frequent-elements/
按出现次数取前 k 个不同整数，保证答案集合唯一，顺序不限。
例子　[4,4,4,8,8,2], k=2 → [4,8]。比较的是次数。
易错　堆里按 (次数,值) 排序。若按 (值,次数) 就变成求最大数。
追问　桶与堆如何选？n 很大、不同值 u 很少时堆省内存。要求线性时间优先桶。"""

from collections import Counter
from heapq import heappush, heappop


# A · 哈希加小顶堆   时间 O(n+u log(k+1)) / 辅助空间 O(u+k)
# 先统计 u 个不同值的次数，再让小顶堆保留频率最高的 k 个。k 接近 n 时无法保证优于全排序的最坏时间。
def solve_a(nums, k):
    heap = []
    for x,f in Counter(nums).items():
        heappush(heap, (f,x))
        if len(heap) > k:
            heappop(heap)
    return [x for f,x in heap]


# B · 按频次分桶   时间 O(n) / 辅助空间 O(n)
# 频数只可能是 1 到 n，直接当数组下标。相同频数放在一桶，从高往低输出到 k 个就停。
def solve_b(nums, k):
    buckets = [[] for _ in range(len(nums)+1)]
    for x,f in Counter(nums).items():
        buckets[f].append(x)
    ans = []
    for bucket in reversed(buckets):
        for x in bucket:
            ans.append(x)
            if len(ans) == k:
                return ans
