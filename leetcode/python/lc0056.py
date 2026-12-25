"""LC 56 · 合并区间 / 区间排序
https://leetcode.cn/problems/merge-intervals/
合并所有相交的闭区间，端点相同也算相交。
例子　[[1,4],[4,5],[8,9]] → [[1,5],[8,9]]。
易错　嵌套时右端取 max，否则 [1,9] 遇到 [2,3] 会错误缩短。
追问　输入已经按起点排好？省掉排序，一遍扫描 O(n)。"""




# A · 端点扫描线   时间 O(n log n) / 辅助空间 O(n)
# 把开始和结束当成两类事件。覆盖数从 0 变为 1 时开段，回到 0 时关段。同坐标必须先处理开始。
def solve_a(intervals):
    events = [(a, 1) for a,b in intervals] + [(b, -1) for a,b in intervals]
    active, ans = 0, []
    for x, delta in sorted(events, key=lambda e: (e[0], -e[1])):
        if active == 0:
            start = x
        active += delta
        if active == 0:
            ans.append([start, x])
    return ans


# B · 按左端排序后合并   时间 O(n log n) / 辅助空间 O(n)
# 起点递增时，新区间只能接上最后一段。一旦新起点越过最后一段的结尾，旧段就可以永久确定。
def solve_b(intervals):
    ans = []
    for a,b in sorted(intervals):
        if not ans or a > ans[-1][1]:
            ans.append([a,b])
        else:
            ans[-1][1] = max(ans[-1][1], b)
    return ans
