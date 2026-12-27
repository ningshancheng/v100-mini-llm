#!/usr/bin/env python3
"""生成 SFT v4 格式任务 5k：数据转换到 JSON/YAML/Markdown 表/列表/CSV；逐条做格式校验。"""
import csv
import io
import json
import os
import random

import yaml

OUT = os.environ.get("SFT_V4_FORMAT_OUT", "data/sft_v4/format_5k.jsonl")
EVAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sft_eval_prompts.jsonl")

NAMES = ["林晓", "陈默", "周岚", "沈清", "顾言", "苏禾", "许宁", "陆川", "叶青", "江宁", "唐可", "宋一", "白露", "程远", "夏至", "温言", "韩梅", "方舟", "秦川", "何夕"]
CITIES = ["北京", "上海", "广州", "深圳", "杭州", "南京", "成都", "武汉", "西安", "苏州", "青岛", "厦门", "长沙", "郑州", "天津", "重庆", "昆明", "大连", "宁波", "无锡"]
JOBS = ["产品经理", "软件工程师", "数据分析师", "设计师", "教师", "医生", "编辑", "研究员", "运营", "会计", "律师", "摄影师"]
BOOKS = ["《小王子》", "《活着》", "《三体》", "《围城》", "《百年孤独》", "《人间草木》", "《平凡的世界》", "《解忧杂货店》", "《边城》", "《朝花夕拾》"]
AUTHORS = ["圣埃克苏佩里", "余华", "刘慈欣", "钱钟书", "加西亚·马尔克斯", "汪曾祺", "路遥", "东野圭吾", "沈从文", "鲁迅"]
PRODUCTS = ["保温杯", "机械键盘", "蓝牙耳机", "台灯", "双肩包", "运动鞋", "咖啡豆", "显示器", "鼠标", "充电宝"]
CATEGORIES = ["家居", "数码", "服饰", "食品", "办公", "运动", "配件"]
COMPANIES = ["星河科技", "青禾文化", "云帆数据", "远山工作室", "六月设计", "北辰教育"]
COURSES = ["数据结构", "机器学习", "现代汉语", "市场营销", "统计学", "操作系统", "英语写作", "产品设计"]
MOVIES = ["《肖申克的救赎》", "《霸王别姬》", "《千与千寻》", "《星际穿越》", "《活着》", "《让子弹飞》", "《海上钢琴师》"]
DIRECTORS = ["弗兰克·德拉邦特", "陈凯歌", "宫崎骏", "克里斯托弗·诺兰", "张艺谋", "姜文", "朱塞佩·托纳多雷"]

rng = random.Random(20261219)
eval_prompts = set()
for line in open(EVAL, encoding="utf-8"):
    rec = json.loads(line)
    if rec.get("kind") == "chat":
        for m in rec["messages"]:
            if m["role"] == "user":
                eval_prompts.add(m["content"].strip())

rows = []
seen_prompts = set()


def add(user, assistant, family):
    if user in eval_prompts or user in seen_prompts:
        return False
    seen_prompts.add(user)
    rows.append({"conversations": [{"role": "user", "content": user},
                                   {"role": "assistant", "content": assistant}],
                 "source": "format_5k", "format": family})
    return True


def rand_person():
    return {"姓名": rng.choice(NAMES), "年龄": rng.randint(18, 60), "城市": rng.choice(CITIES)}


def rand_product():
    return {"名称": rng.choice(PRODUCTS), "类别": rng.choice(CATEGORIES),
            "价格": rng.choice([29, 39, 59, 89, 129, 199, 299, 399]),
            "库存": rng.randint(5, 200)}


def rand_book():
    return {"书名": rng.choice(BOOKS), "作者": rng.choice(AUTHORS),
            "价格": rng.choice([25, 32, 45, 58, 68, 79]),
            "出版社": rng.choice(["人民文学出版社", "中信出版社", "上海译文出版社", "译林出版社"])}


def rand_city():
    return {"城市": rng.choice(CITIES), "省份": rng.choice(["广东", "江苏", "浙江", "四川", "山东", "湖北", "福建", "陕西"]),
            "人口": rng.randint(300, 2200), "面积": rng.randint(1000, 16000)}


def rand_student():
    return {"姓名": rng.choice(NAMES), "学号": f"2026{rng.randint(1000,9999)}",
            "专业": rng.choice(COURSES), "年级": rng.choice(["大一", "大二", "大三", "大四"])}


def rand_movie():
    return {"片名": rng.choice(MOVIES), "导演": rng.choice(DIRECTORS),
            "年份": rng.choice([1993, 1994, 2001, 2014, 2010, 1997]), "评分": rng.choice([8.6, 8.8, 9.0, 9.2, 9.6, 9.7])}


def vals(d, sep="；"):
    return sep.join(f"{k}：{v}" for k, v in d.items())


def json_obj():
    kind = rng.choice(["person", "product", "book", "city", "student", "movie"])
    if kind == "person":
        d = rand_person(); desc = "一个人的信息"
    elif kind == "product":
        d = rand_product(); desc = "一件商品的信息"
    elif kind == "book":
        d = rand_book(); desc = "一本书的信息"
    elif kind == "city":
        d = rand_city(); desc = "一个城市的信息"
    elif kind == "student":
        d = rand_student(); desc = "一个学生的信息"
    else:
        d = rand_movie(); desc = "一部电影的信息"
    pre = rng.choice(["请把以下信息转换成 JSON 对象：", "把下面的信息写成 JSON：", "请将以下内容输出为合法 JSON："])
    tail = rng.choice(["只输出 JSON，不要解释。", "不要输出多余文字。", "请严格使用合法 JSON。"])
    user = f"{pre}{desc}。{vals(d)}。{tail}"
    ans = json.dumps(d, ensure_ascii=False, indent=2)
    json.loads(ans)
    add(user, ans, "json_object")


def json_array():
    items = [rand_book() for _ in range(rng.randint(2, 4))]
    lines = []
    for i, it in enumerate(items, 1):
        lines.append(f"{i}. {vals(it)}")
    user = f"请把以下 {len(items)} 本书转换成 JSON 数组，每项包含书名、作者、价格和出版社。\n" + "\n".join(lines) + "\n只输出 JSON，不要解释。"
    ans = json.dumps(items, ensure_ascii=False, indent=2)
    json.loads(ans)
    add(user, ans, "json_array")


def yaml_obj():
    kind = rng.choice(["product", "student", "city", "movie"])
    if kind == "product":
        d = rand_product(); desc = "一件商品的信息"
    elif kind == "student":
        d = rand_student(); desc = "一个学生的信息"
    elif kind == "city":
        d = rand_city(); desc = "一个城市的信息"
    else:
        d = rand_movie(); desc = "一部电影的信息"
    pre = rng.choice(["请把以下信息转换成 YAML：", "用 YAML 格式表示以下内容：", "请将以下内容输出为 YAML："])
    user = f"{pre}{desc}。{vals(d)}。只输出 YAML，不要解释。"
    ans = yaml.safe_dump(d, allow_unicode=True, sort_keys=False).strip()
    assert isinstance(yaml.safe_load(ans), dict)
    add(user, ans, "yaml")


def markdown_table():
    n = rng.randint(3, 5)
    items = [rand_product() for _ in range(n)]
    cols = ["名称", "类别", "价格"]
    data_lines = [f"{i+1}. {vals({c: it[c] for c in cols})}" for i, it in enumerate(items)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for it in items:
        lines.append("| " + " | ".join(str(it[c]) for c in cols) + " |")
    ans = "\n".join(lines)
    assert ans.count("\n") == n + 1
    user = f"请把以下 {n} 件商品信息整理成 Markdown 表格：\n" + "\n".join(data_lines) + "\n只输出表格，不要解释。"
    add(user, ans, "markdown_table")


def bullet_list():
    n = rng.randint(4, 6)
    items = rng.sample(PRODUCTS, n)
    pre = rng.choice(["请用无序列表列出", "用 Markdown 无序列表输出"])
    user = f"{pre}这 {n} 件商品：{'、'.join(items)}。每行一项，只输出列表。"
    ans = "\n".join("- " + x for x in items)
    assert all(line.startswith("- ") for line in ans.splitlines())
    add(user, ans, "bullet_list")


def csv_table():
    n = rng.randint(3, 5)
    items = [rand_product() for _ in range(n)]
    data_lines = [f"{i+1}. {vals({c: it[c] for c in ['名称','类别','价格','库存']})}" for i, it in enumerate(items)]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["名称", "类别", "价格", "库存"])
    for it in items:
        w.writerow([it["名称"], it["类别"], it["价格"], it["库存"]])
    ans = buf.getvalue().strip()
    parsed = list(csv.reader(io.StringIO(ans)))
    assert len(parsed) == n + 1 and all(len(x) == 4 for x in parsed)
    user = f"请把以下 {n} 件商品信息转换成 CSV，第一行为表头：\n" + "\n".join(data_lines) + "\n只输出 CSV，不要解释。"
    add(user, ans, "csv")


def main():
    plans = [(json_obj, 1000), (json_array, 750), (yaml_obj, 1000),
             (markdown_table, 1000), (bullet_list, 750), (csv_table, 500)]
    for fn, n in plans:
        got = 0
        guard = 0
        while got < n and guard < n * 60:
            before = len(rows)
            fn()
            if len(rows) > before:
                got += 1
            guard += 1
        print(fn.__name__, got, "rows", flush=True)
    print("total", len(rows))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
