"""LC 215 · 数组中的第K个最大元素 / 固定容量堆
https://leetcode.cn/problems/kth-largest-element-in-an-array/
找降序排列后的第 k 个值，重复计入名次，1≤k≤n。
例子　[5,5,3,1], k=2 → 5。不能先去重。
易错　维护前 k 大要用小顶堆，堆顶是这 k 个里最小的。
追问　要求平均线性时间？用快速选择，随机选枢轴后只处理目标所在分区，最坏 O(n²)。"""

from heapq import heappush, heapreplace


# A · 全部排序   时间 O(n log n) / 辅助空间 O(n)
# 按升序排列后从尾部取第 k 个。实现简洁，适合离线数据或还要回答多个名次。
def solve_a(nums, k):
    return sorted(nums)[-k]


# B · 保留前 k 大   时间 O(n log(k+1)) / 辅助空间 O(k)
# 堆未满就加，满后只有大于堆顶才有资格替换。读完任何前缀，堆都保留当前最大的至多 k 项，适合流式输入。
def solve_b(nums, k):
    heap = []
    for x in nums:
        if len(heap) < k:
            heappush(heap, x)
        elif x > heap[0]:
            heapreplace(heap, x)
    return heap[0]
