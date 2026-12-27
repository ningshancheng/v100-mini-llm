#!/usr/bin/env python3
"""生成 20k 条短代码任务（Python），带执行校验；用于补 SFT v4 的短代码缺口。"""
import json
import os
import random

OUT = os.environ.get("SFT_V4_SHORTCODE_OUT", "data/sft_v4/short_code_20k.jsonl")
EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_eval_prompts.jsonl")
rng = random.Random(20261219)

eval_prompts = set()
for line in open(EVAL, encoding="utf-8"):
    rec = json.loads(line)
    if rec.get("kind") == "chat":
        for m in rec["messages"]:
            if m["role"] == "user":
                eval_prompts.add(m["content"].strip())

rows = []
seen = set()
FUN_NAMES = ["solve", "compute", "calc", "process", "handle", "transform", "func", "run"]
NAMES = ["sum_values", "total", "sum_all", "add_up", "calc_sum", "sum_list", "list_sum", "sum_items"]


def add_task(desc, code_builder, name, args, expected, call_repr=None, kind="formula"):
    call = call_repr or f"{name}({', '.join(repr(a) for a in args)})"
    expected_repr = repr(expected)
    wordings = [
        f"请用 Python 写一个函数 `{name}`，{desc}。例如 `{call}` 应返回 `{expected_repr}`。",
        f"实现一个 Python 函数 `{name}`：{desc}。当输入为 `{call}` 时，结果应为 `{expected_repr}`。",
        f"写一个 Python 函数 `{name}`，要求：{desc}。示例：`{call}` -> `{expected_repr}`。",
        f"请编写函数 `{name}`，{desc}；例如 `{call}` 返回 `{expected_repr}`。",
        f"帮我实现 Python 函数 `{name}`，{desc}。请给出代码和简短说明。",
    ]
    prompt = rng.choice(wordings)
    if prompt in eval_prompts or prompt in seen:
        return False
    code = code_builder(name)
    # 执行校验
    ns = {}
    try:
        exec(code, ns)
        f = ns[name]
        actual = f(*args)
        if actual != expected:
            return False
    except Exception:
        return False
    assistant = f"实现如下：\n\n```python\n{code}\n```\n\n例如 `{call}` 的结果是 `{expected_repr}`。"
    seen.add(prompt)
    rows.append({"conversations": [{"role": "user", "content": prompt},
                                   {"role": "assistant", "content": assistant}],
                 "source": "short_code_synthetic", "kind": kind})
    return True


# ---------------- 公式类（8k） ----------------
FORMULAS = [
    ("返回 a + b", "a + b", lambda a, b: a + b, 1),
    ("返回 a - b", "a - b", lambda a, b: a - b, 1),
    ("返回 a * b", "a * b", lambda a, b: a * b, 1),
    ("返回 a + b * 2", "a + b * 2", lambda a, b: a + b * 2, 1),
    ("返回 (a + b) * 2", "(a + b) * 2", lambda a, b: (a + b) * 2, 1),
    ("返回 a * a + b", "a * a + b", lambda a, b: a * a + b, 1),
    ("返回 a * b - 10", "a * b - 10", lambda a, b: a * b - 10, 1),
    ("返回 a 与 b 的差的绝对值", "abs(a - b)", lambda a, b: abs(a - b), 1),
    ("返回 a 与 b 中的较大值再加较小值", "max(a, b) + min(a, b)", lambda a, b: max(a, b) + min(a, b), 1),
    ("返回 a + b + 1", "a + b + 1", lambda a, b: a + b + 1, 1),
    ("返回 a * 2 - b", "a * 2 - b", lambda a, b: a * 2 - b, 1),
    ("返回 (a - b) * (a + b)", "(a - b) * (a + b)", lambda a, b: (a - b) * (a + b), 1),
    ("返回 a 的平方加 b 的平方", "a * a + b * b", lambda a, b: a * a + b * b, 1),
    ("返回 a * 3 + b * 2", "a * 3 + b * 2", lambda a, b: a * 3 + b * 2, 1),
    ("返回 (a + 1) * (b - 1)", "(a + 1) * (b - 1)", lambda a, b: (a + 1) * (b - 1), 1),
    ("返回 a + b 的三倍", "(a + b) * 3", lambda a, b: (a + b) * 3, 1),
    ("返回 a 的平方减去 b", "a * a - b", lambda a, b: a * a - b, 1),
    ("返回 a * b + a + b", "a * b + a + b", lambda a, b: a * b + a + b, 1),
    ("返回 a 除以 2 再加上 b", "a // 2 + b", lambda a, b: a // 2 + b, 1),
    ("返回 a 的 2 倍与 b 的 2 倍之差", "a * 2 - b * 2", lambda a, b: a * 2 - b * 2, 1),
]


def gen_formula(target=8000):
    per = target // len(FORMULAS)
    got = 0
    for desc, expr, ev, _ in FORMULAS:
        n = 0
        guard = 0
        while n < per and guard < per * 30:
            guard += 1
            name = rng.choice(FUN_NAMES + ["compute_value", "formula", "do_math"])
            a = rng.randint(-20, 50); b = rng.randint(-20, 50)
            if "a // 2" in expr:
                pass
            expected = ev(a, b)
            if add_task(desc, lambda nm, e=expr: f"def {nm}(a, b):\n    return {e}", name, (a, b), expected, kind="formula"):
                n += 1; got += 1
    print("formula", got, flush=True)


# ---------------- 列表/字符串/工具类（10k） ----------------
UTILS = [
    ("返回列表 nums 中所有元素的和", "def {name}(nums):\n    total = 0\n    for x in nums:\n        total += x\n    return total",
     lambda nums: sum(nums), lambda: [rng.randint(-10, 30) for _ in range(rng.randint(2, 7))], "nums"),
    ("返回列表 nums 中的最大值", "def {name}(nums):\n    m = nums[0]\n    for x in nums:\n        if x > m:\n            m = x\n    return m",
     lambda nums: max(nums), lambda: [rng.randint(-10, 50) for _ in range(rng.randint(2, 7))], "nums"),
    ("统计列表 nums 中偶数的个数", "def {name}(nums):\n    c = 0\n    for x in nums:\n        if x % 2 == 0:\n            c += 1\n    return c",
     lambda nums: sum(1 for x in nums if x % 2 == 0), lambda: [rng.randint(0, 50) for _ in range(rng.randint(2, 8))], "nums"),
    ("返回字符串 s 的倒序", "def {name}(s):\n    return s[::-1]",
     lambda s: s[::-1], lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 8))), "s"),
    ("返回字符串 s 中元音字母（a/e/i/o/u）的个数", "def {name}(s):\n    c = 0\n    for ch in s.lower():\n        if ch in 'aeiou':\n            c += 1\n    return c",
     lambda s: sum(1 for ch in s.lower() if ch in "aeiou"), lambda: "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 10))), "s"),
    ("判断字符串 s 是否为回文串", "def {name}(s):\n    return s == s[::-1]",
     lambda s: s == s[::-1], lambda: "".join(rng.choice("abccba") for _ in range(rng.randint(2, 7))), "s"),
    ("返回 n 的阶乘（n 为非负整数）", "def {name}(n):\n    r = 1\n    for i in range(1, n + 1):\n        r *= i\n    return r",
     lambda n: __import__("math").factorial(n), lambda: rng.randint(0, 8), "n"),
    ("判断整数 n 是否为质数", "def {name}(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True",
     lambda n: n >= 2 and all(n % i for i in range(2, int(n ** 0.5) + 1)), lambda: rng.randint(0, 80), "n"),
    ("返回斐波那契数列的第 n 项（F(0)=0, F(1)=1）", "def {name}(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
     lambda n: (lambda a, b, k: __import__("functools").reduce(lambda x, _: (x[1], x[0] + x[1]), range(k), (0, 1))[0])(0, 1, n), lambda: rng.randint(0, 15), "n"),
    ("返回列表 nums 去除重复元素后的结果（保持原顺序）", "def {name}(nums):\n    out = []\n    for x in nums:\n        if x not in out:\n            out.append(x)\n    return out",
     lambda nums: list(dict.fromkeys(nums)), lambda: [rng.randint(0, 8) for _ in range(rng.randint(2, 8))], "nums"),
    ("返回列表 nums 升序排序后的新列表", "def {name}(nums):\n    return sorted(nums)",
     lambda nums: sorted(nums), lambda: [rng.randint(-10, 30) for _ in range(rng.randint(2, 8))], "nums"),
    ("返回列表 nums 的平均值（浮点数）", "def {name}(nums):\n    return sum(nums) / len(nums)",
     lambda nums: sum(nums) / len(nums), lambda: [rng.randint(0, 30) for _ in range(rng.randint(2, 7))], "nums"),
    ("返回 target 在列表 nums 中第一次出现的下标，找不到返回 -1", "def {name}(nums, target):\n    for i, x in enumerate(nums):\n        if x == target:\n            return i\n    return -1",
     lambda nums, target: nums.index(target) if target in nums else -1, None, "nums, target"),
    ("返回列表 nums 中第二大的不同元素（假设至少有两个不同元素）", "def {name}(nums):\n    vals = sorted(set(nums))\n    return vals[-2]",
     lambda nums: sorted(set(nums))[-2], lambda: rng.sample(range(0, 12), rng.randint(2, 6)), "nums"),
    ("返回整数 n 的各位数字之和", "def {name}(n):\n    s = 0\n    for ch in str(abs(n)):\n        s += int(ch)\n    return s",
     lambda n: sum(int(ch) for ch in str(abs(n))), lambda: rng.randint(0, 9999), "n"),
    ("返回 a 和 b 的最大公约数", "def {name}(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
     lambda a, b: __import__("math").gcd(a, b), None, "a, b"),
    ("返回 base 的 exp 次幂（exp 为非负整数）", "def {name}(base, exp):\n    return base ** exp",
     lambda base, exp: base ** exp, None, "base, exp"),
    ("返回列表 nums 中所有正整数组成的新列表", "def {name}(nums):\n    return [x for x in nums if x > 0]",
     lambda nums: [x for x in nums if x > 0], lambda: [rng.randint(-5, 20) for _ in range(rng.randint(2, 8))], "nums"),
    ("返回列表 nums 的最小值和最大值（按 (min, max) 返回）", "def {name}(nums):\n    return (min(nums), max(nums))",
     lambda nums: (min(nums), max(nums)), lambda: [rng.randint(-10, 30) for _ in range(rng.randint(2, 7))], "nums"),
]

DISTINCT_NAMES = ["sum_values", "total", "calc_total", "get_result"]


def gen_utils(target=10000):
    per = target // len(UTILS)
    got = 0
    for desc, code, ev, gen_one, argkind in UTILS:
        n = 0; guard = 0
        while n < per and guard < per * 40:
            guard += 1
            name = rng.choice(DISTINCT_NAMES + FUN_NAMES)
            if argkind == "nums, target":
                nums = [rng.randint(0, 8) for _ in range(rng.randint(2, 7))]
                target = rng.randint(0, 8)
                args = (nums, target); expected = ev(nums, target)
            elif argkind == "nums":
                nums = gen_one(); args = (nums,); expected = ev(nums)
            elif argkind == "n":
                narg = gen_one(); args = (narg,); expected = ev(narg)
            elif argkind == "s":
                sarg = gen_one(); args = (sarg,); expected = ev(sarg)
            else:  # a, b / base, exp
                a = rng.randint(1, 30); b = rng.randint(1, 12)
                args = (a, b); expected = ev(a, b)
            if "平均" in desc:
                expected = ev(args[0])
            if "最大公约数" in desc or "a 和 b" in desc:
                pass
            if add_task(desc, lambda nm, c=code: c.format(name=nm), name, args, expected, kind="utility"):
                n += 1; got += 1
    print("utility", got, flush=True)


# ---------------- 条件类（2k） ----------------
CONDS = [
    ("根据分数 score 返回等级：90 及以上 A，80–89 B，70–79 C，60–69 D，60 以下 E",
     "def {name}(score):\n    if score >= 90:\n        return 'A'\n    if score >= 80:\n        return 'B'\n    if score >= 70:\n        return 'C'\n    if score >= 60:\n        return 'D'\n    return 'E'",
     lambda s: "A" if s >= 90 else "B" if s >= 80 else "C" if s >= 70 else "D" if s >= 60 else "E", lambda: rng.randint(0, 100), "score"),
    ("判断年份 year 是否为闰年（能被 4 整除且不能被 100 整除，或能被 400 整除）",
     "def {name}(year):\n    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)",
     lambda y: y % 4 == 0 and (y % 100 != 0 or y % 400 == 0), lambda: rng.randint(1900, 2100), "year"),
    ("返回三个数 a、b、c 中的最大值", "def {name}(a, b, c):\n    return max(a, b, c)",
     lambda a, b, c: max(a, b, c), None, "a, b, c"),
    ("判断整数 n 是否为偶数", "def {name}(n):\n    return n % 2 == 0", lambda n: n % 2 == 0, lambda: rng.randint(0, 50), "n"),
    ("根据年龄 age 返回票价：6 岁以下 0，6–17 岁 50，18 岁及以上 100",
     "def {name}(age):\n    if age < 6:\n        return 0\n    if age < 18:\n        return 50\n    return 100",
     lambda a: 0 if a < 6 else 50 if a < 18 else 100, lambda: rng.randint(0, 80), "age"),
    ("根据不同消费金额 amount 返回折扣：满 200 减 20，满 100 减 10，否则不减",
     "def {name}(amount):\n    if amount >= 200:\n        return amount - 20\n    if amount >= 100:\n        return amount - 10\n    return amount",
     lambda a: a - 20 if a >= 200 else a - 10 if a >= 100 else a, lambda: rng.randint(0, 300), "amount"),
    ("判断年龄 age 是否达到投票年龄（18 岁及以上）", "def {name}(age):\n    return age >= 18", lambda a: a >= 18, lambda: rng.randint(0, 80), "age"),
    ("根据订单金额 amount 返回运费：满 99 免运费（0），否则 10", "def {name}(amount):\n    return 0 if amount >= 99 else 10", lambda a: 0 if a >= 99 else 10, lambda: rng.randint(0, 200), "amount"),
    ("根据温度 temp 返回建议：30 及以上返回'热'，10–29 返回'舒适'，低于 10 返回'冷'",
     "def {name}(temp):\n    if temp >= 30:\n        return '热'\n    if temp >= 10:\n        return '舒适'\n    return '冷'",
     lambda t: "热" if t >= 30 else "舒适" if t >= 10 else "冷", lambda: rng.randint(-10, 40), "temp"),
    ("判断三条边 a、b、c 是否能构成三角形（任意两边之和大于第三边）",
     "def {name}(a, b, c):\n    return a + b > c and a + c > b and b + c > a",
     lambda a, b, c: a + b > c and a + c > b and b + c > a, None, "a, b, c"),
]


def gen_conds(target=2000):
    per = target // len(CONDS)
    got = 0
    for desc, code, ev, gen_one, argkind in CONDS:
        n = 0; guard = 0
        while n < per and guard < per * 50:
            guard += 1
            name = rng.choice(DISTINCT_NAMES + FUN_NAMES)
            if argkind == "a, b, c":
                a, b, c = rng.randint(1, 20), rng.randint(1, 20), rng.randint(1, 20)
                args = (a, b, c); expected = ev(a, b, c)
            elif argkind == "a, b":
                a, b = rng.randint(1, 20), rng.randint(1, 20); args = (a, b); expected = ev(a, b)
            else:
                x = gen_one(); args = (x,); expected = ev(x)
            if add_task(desc, lambda nm, c=code: c.format(name=nm), name, args, expected, kind="condition"):
                n += 1; got += 1
    print("condition", got, flush=True)


def main():
    gen_formula(8000)
    gen_utils(10000)
    gen_conds(2000)
    print("total", len(rows))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
