# Python 小练习（给写 JS 的同学看）
# 类比：print ≈ console.log；def ≈ function；None ≈ null/undefined（更接近 null）

from sympy.matrices.expressions.blockmatrix import bc_block_plus_ident


print("hello world")  # 控制台输出一行，类似 console.log("hello world")
print("hello world")

# def：定义函数。类型注解 a:int, b:int -> int 仅提示用，运行时不强制检查（除非用 mypy 等工具）
# 类比 JS：function add(a, b) { return a + b; }
def add(a: int, b: int) -> int:
    return a + b

print(add(1, 2))  # 调用函数，打印 3

# range(10) 生成 0..9 的「惰性序列」，类似 JS 里可迭代对象（不是数组本身）
# type(...) 打印类型，类似 console.log(typeof x)（但 Python 的 type 更精确）
print(type(range(10)))  # 输出 <class 'range'>

# for i in range(10)：i 会依次是 0,1,...,9；循环结束后 i 仍保留为最后一次的值 9（函数作用域外也存在）
for i in range(10):
    print(i)
print(i)  # 这里打印的是 9（循环变量泄漏到外层，和 JS 的 var 在 for 里有点像，但 let 不会）

# None：Python 的空值，类似 JS 的 null（不是 undefined）
v = None

str1 = "aaa"  # 字符串字面量，类似 const str1 = "aaa"

# 下面是被注释掉的字符串方法示例（解开即可运行）：
# str1.startswith("a")   # 是否以 "a" 开头 → True
# str1.endswith("a")     # 是否以 "a" 结尾 → True
# str1.find("a")         # 第一次出现下标 → 0（找不到返回 -1，类似 indexOf）
# str1.rfind("a")        # 从右边找第一次出现 → 2
# str1.replace("a", "b") # 替换，返回新字符串 "bbb"（原串不变，类似不可变字符串）
# str1.split("a")        # 按 "a" 切分 → ['', '', '', '']（注意首尾空串）
# str1.join(["a","b","c"])  # ❌ 错误写法：join 是「分隔符串」的方法，应写成 ",".join([...])
# str1.strip()           # 去首尾空白
# str1.lstrip()          # 只去左侧空白

# def add1(...) 里只有 pass：表示「空实现」，占位，类似 JS 里空函数体 {}

# or：短路或，和 JS 一样；== 比较相等
# str1 == "aa" → False；"aaa" == "bb" → False；所以 cc 为 False（布尔值，不是 None）
cc = str1 == "aa" or str1 == "bb"
vvv1='222'
vv2="fff"
vv3="""abcv"""
bc_block_plus_ident=vv3[::-1]
a=1
b2={'a':1,'b':2}
for k,v in b2.items():
    print(k,v)
print(b2.get('a',0))
print("==============================="*20)
aaa=[(1,2),2,3]
a={"a":1,"b":2}
a="a"
vvv="""f
fgfgfgfgf
fggfgfgf
ggfgfgf
gggfgfgf
ggggfgfgf"""
print(vvv)
print(cc)  # 打印 False

# 注意：cc 只能是 True 或 False，永远不会是 None
# 因此「if cc is not None」对 True/False 都为真（因为布尔值不是 None），下面 elif 实际永远进不去
# JS 类比：if (cc != null) —— 但 cc 是 boolean，不是 null，所以总是成立
if cc is not None:
    print("cc is not None")  # 会执行这一行（无论 cc 是 True 还是 False）
elif cc is None:
    print("cc is None")  # 对当前 cc 来说永远不会执行

# is / is not：判断「是否是同一个对象」，布尔比较 None 时常用 is None
# 若你想根据真假分支，应写：if cc: ... else: ...

# if i == 5:
#     break  # break 只能用在循环里；若取消注释且不在 for 内会语法错误
def aa(a:int=2, b:str="aa") -> int:
    pass
aa(2,"ff")