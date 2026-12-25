"""在本文件所在目录或其他目录运行 python3 tests.py。仅需标准库。"""
import copy, itertools, random, runpy, math
from pathlib import Path
rng=random.Random(2026)
root=Path(__file__).resolve().parent/'python'
cases={
1:[(([3,3],6),[0,1]),(([2,7,11,15],9),[0,1]),(([-2,1,2,5],0),[0,2])],
49:[((['tea','eat','hi'],),[['eat','tea'],['hi']]),((['','aab','abb',''],),[['',''],['aab'],['abb']])],
128:[(([9,2,1,3,2],),3),(([],),0),(([-1,0,1,99],),3)],
283:[(([0,3,0,2],),[3,2,0,0]),(([0,0],),[0,0]),(([1],),[1])],
15:[(([-1,0,1,2,-1],),[[-1,-1,2],[-1,0,1]]),(([0]*4,),[[0,0,0]]),(([1,2,3],),[])],
11:[(([1,5,2,4],),8),(([0,0],),0),(([1,8,6,2,5,4,8,3,7],),49)],
238:[(([2,0,4],),[0,8,0]),(([0,0,1],),[0,0,0]),(([-1,2,3],),[6,-3,-2])],
56:[(([[1,4],[4,5],[8,9]],),[[1,5],[8,9]]),(([[2,3],[1,9],[9,9]],),[[1,9]]),(([[1,1]],),[[1,1]])],
704:[(([1,4,9],9),2),(([1],2),-1),(([],3),-1)],
34:[(([1,3,3,5],3),[1,2]),(([2,2],2),[0,1]),(([],2),[-1,-1])],
33:[(([4,5,6,1,2],1),3),(([3,1],1),1),(([1],0),-1)],
69:[((x,),math.isqrt(x)) for x in [0,1,2,4,8,9,10,2**31-1]],
3:[(('abba',),2),(('',),0),(('abcabcbb',),3)],
438:[(('abab','ab'),[0,1,2]),(('aaa','aa'),[0,1]),(('a','ab'),[])],
209:[((7,[2,3,1,2,4,3]),2),((2,[3]),1),((9,[1,1]),0)],
76:[(('BAAC','AAC'),'AAC'),(('ADOBECODEBANC','ABC'),'BANC'),(('a','aa'),''),(('abca','a'),'a')],
200:[(([list('10'),list('01')],),2),(([list('111'),list('101')],),1),(([['0']],),0)],
207:[((2,[[1,0],[0,1]]),False),((4,[[1,0],[2,0],[3,1],[3,2]]),True),((1,[[0,0]]),False),((1,[]),True)],
994:[(([[2,1,1,1,2]],),2),(([[0,2]],),0),(([[1]],),-1),(([[2,1,1],[1,1,0],[0,1,1]],),4)],
215:[(([5,5,3,1],2),5),(([-5,-6],2),-6)],
347:[(([4,4,4,8,8,2],2),[4,8]),(([1],1),[1])],
70:[((1,),1),((2,),2),((4,),5),((10,),89)],
198:[(([2,7,9,3,1],),12),(([1],),1),(([2,1,1,2],),4)],
322:[(([1,3,4],6),2),(([2],3),-1),(([3],0),0),(([1,2,5],11),3)],
300:[(([3,5,2,4,6],),3),(([3]*4,),1),(([5,4,3],),1)],
53:[(([-3,-1,-2],),-1),(([-2,1,-3,4,-1,2,1,-5,4],),6),(([0],),0)],
152:[(([-2,3,-4],),24),(([-2,0,-1],),0),(([-3],),-3)],
62:[((3,3),6),((3,7),28),((1,1),1),((1,8),1)],
64:[(([[1,3],[2,1]],),4),(([[9]],),9),(([[1,3,1],[1,5,1],[4,2,1]],),7)],
1143:[(('abcde','ace'),3),(('aa','bb'),0),(('abc','abc'),3),(('aba','aab'),2)],
139:[(('cars',['car','ca','rs']),True),(('catsandog',['cat','sand','cats','dog','and']),False),(('aa',['a']),True)],
46:[(([1,2],),[[1,2],[2,1]]),(([1,2,3],),list(itertools.permutations([1,2,3])))],
78:[(([1,2],),[[],[1],[2],[1,2]]),(([9],),[[],[9]])],
39:[(([2,3,6,7],7),[[2,2,3],[7]]),(([2],1),[]),(([3,2],6),[[2,2,2],[3,3]])],
79:[(([list('AB'),list('CD')],word),ok) for word,ok in [('ABD',True),('ABA',False),('AD',False),('DCAB',True)]]
}
for _ in range(35):
    a=[rng.randint(-5,5) for _ in range(rng.randint(2,9))]
    b=sorted(set(a))
    k=rng.randrange(len(b))
    rot=b[k:]+b[:k]
    t=rng.randint(-6,6)
    cases[33].append(((rot,t),rot.index(t) if t in rot else -1))
    cases[34].append(((sorted(a),t),[sorted(a).index(t),len(a)-1-sorted(a,reverse=True).index(t)] if t in a else [-1,-1]))
    cases[15].append(((a,),set(x for x in itertools.combinations(sorted(a),3) if sum(x)==0)))
    cases[238].append(((a,),[math.prod(a[:j]+a[j+1:]) for j in range(len(a))]))
    for num,op in [(53,sum),(152,math.prod)]:
        cases[num].append(((a,),max(op(a[i:j]) for i in range(len(a)) for j in range(i+1,len(a)+1))))
    s=''.join(rng.choices('abc',k=10))
    p=''.join(rng.choices('abc',k=3))
    cases[438].append(((s,p),[i for i in range(8) if sorted(s[i:i+3])==sorted(p)]))
    from collections import Counter
    candidates=[s[i:j] for i in range(len(s)) for j in range(i+1,len(s)+1) if not (Counter(p)-Counter(s[i:j]))]
    cases[76].append(((s,p),min(candidates,key=len,default='')))
    cases[3].append(((s,),max(j-i for i in range(len(s)) for j in range(i,len(s)+1) if len(set(s[i:j]))==j-i)))
def norm(n,res):
    if n in [49,15,78,39]:
        return sorted(tuple(sorted(row)) for row in res)
    if n==46:
        return sorted(tuple(row) for row in res)
    if n in [1,347]:
        return sorted(res)
    return res
def check(n,d,l):
    f=d.get('solve_'+l)
    if n in cases:
        for args,expected in cases[n]:
            params=copy.deepcopy(args)
            res=f(*params)
            if n==283:
                assert res is None
                res=params[0]
            if n in (46,79):
                assert params==args
            assert norm(n,res)==norm(n,expected),(n,l,args,res,expected)
        return len(cases[n])
    def chain(a,last=None):
        for x in reversed(a):
            last=d['ListNode'](x,last)
        return last
    def array(p):
        values=[]
        while p:
            assert len(values)<100
            values.append(p.val)
            p=p.next
        return values
    if n==206:
        for a in [[],[1],[1,2,3]]:
            assert array(f(chain(a)))==a[::-1]
    elif n==21:
        for a,b in [([],[]),([],[0]),([1,4],[2,3])]:
            assert array(f(chain(a),chain(b)))==sorted(a+b)
    elif n==141:
        p=chain([1,1,1])
        assert not f(p)
        p.next.next.next=p.next
        assert f(p)
        assert not f(None)
    elif n==19:
        for i in [1,2,3]:
            a=[1,2,3]
            y=f(chain(a),i)
            a.pop(-i)
            assert array(y)==a
    elif n==160:
        p=chain([3,4])
        assert f(chain([1],p),chain([1,2],p)) is p
        assert f(chain([1]),chain([1])) is None
        assert f(None,p) is None
    elif n==23:
        for xs in [[],[[],[]],[[1,4],[1,3],[2]]]:
            assert array(f([chain(a) for a in xs]))==sorted(sum(xs,[]))
    elif n in (104,102,226,98,236):
        T=d['TreeNode']
        a=T(4)
        b=T(2,a)
        c=T(3)
        r=T(1,b,c)
        if n==104:
            assert [f(None),f(a),f(r)]==[0,1,3]
        if n==102:
            assert [f(None),f(a),f(r)]==[[],[[4]],[[1],[2,3],[4]]]
        if n==226:
            assert f(None) is None
            assert f(r) is r and r.right.right is a and r.left is c
            assert f(r).left.left is a
        if n==98:
            assert not f(T(5,T(1),T(7,T(4),T(8))))
            assert not f(T(3,T(3)))
            assert f(T(2,T(1),T(3)))
        if n==236:
            assert f(r,b,a) is b
            assert f(r,a,c) is r
            assert f(r,r,b) is r
    elif n==146:
        obj=d['LRUCache'+l.upper()](2)
        obj.put(1,1)
        obj.put(2,2)
        assert obj.get(1)==1
        obj.put(3,3)
        assert obj.get(2)==-1
        obj.put(1,5)
        obj.put(4,4)
        assert (obj.get(3),obj.get(1))==(-1,5)
    elif n==295:
        obj=d['MedianFinder'+l.upper()]()
        for x,want in [(5,5),(1,3),(3,3),(-1,2),(3,3)]:
            obj.addNum(x)
            assert obj.findMedian()==want
        return 5
    else:
        raise ValueError(n)
    return 3
assert __debug__, '请用普通 python3 执行，不要使用 -O'
files=list(sorted(root.glob('lc*.py')))
assert len(files)==48
total=0
for file in files:
    d=runpy.run_path(str(file))
    n=int(file.stem[2:])
    for l in 'ab':
        total+=check(n,d,l)
print('已通过 48 题 / 96 种解法 /', total,'次用例检查。')
