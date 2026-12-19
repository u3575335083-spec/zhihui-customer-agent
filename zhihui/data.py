"""Generate labelled synthetic text. No transcripts or real order data are used."""
import argparse
import json
from itertools import product
from pathlib import Path
import random

LABELS = {
    "order": "订单详情", "tracking": "物流查询", "refund": "请求退款",
    "refund_status": "退款进度", "knowledge": "政策问答", "hello": "闲聊", "uncertain": "需要澄清",
}
CODES = dict(zip("ABCDEFG", LABELS))

UTTERANCES = {
    "order": ["查订单", "我买了什么", "订单状态", "查下实付金额", "查看订单明细", "商品多少钱", "看看我这单", "订单信息"],
    "tracking": ["包裹在哪", "查物流", "快递到哪了", "谁签收的", "东西寄出没", "货走到哪里了", "有没有派送", "现在送到哪儿了"],
    "refund": ["申请退款", "我要退款", "办理退款", "发起退款", "帮我退款", "我想申请退款", "给我退款", "申请模拟退款"],
    "refund_status": ["退款进度", "查看退款状态", "我这笔钱退了吗", "退款记录", "退款申请到哪一步了", "退款成功了吗", "这单退了吗", "售后办到哪了"],
    "knowledge": ["怎么开发票", "退款多久到账", "积分什么时候发", "能改地址吗", "优惠券能叠加吗", "退货有什么条件", "保修多久", "运费怎么算"],
    "hello": ["你好", "在吗", "下午好", "有人吗", "多谢啦", "早上好", "嗨", "嗨你好"],
    "uncertain": ["查订单还是退款呢", "先查物流再退掉", "能不能帮我弄一下", "想退又不太想退", "怎么办", "查价还是查物流好呢", "订单和退款都查下", "我不知道选哪个"],
}
# Disjoint wording for a quick diagnostic, never part of synthetic training.
HOLDOUT = {
    "order": "这笔单子上总共花了多少？", "tracking": "小哥现在送到哪里啦？",
    "refund": "我决定了，请发起退款", "refund_status": "上周提交的退款有结果了吗",
    "knowledge": "可不可以同时使用两张券？", "hello": "客服早安呀", "uncertain": "不确定要不要退，还是先查一下？",
}


def samples(seed=42):
    rng = random.Random(seed)
    groups = []
    for intent, utterances in UTTERANCES.items():
        orders = ["", "DEMO-1001 ", "DEMO-1002 ", "DEMO-1003 ", "DEMO-4321 "]
        if intent == "hello":
            orders = ["", "喂，", "哈喽！", "打扰一下，", "客服，"]
        rows = [
            {"message": head + oid + question + tail, "intent": intent}
            for head, oid, question, tail in product(
                ["", "请问，", "麻烦了，", "您好，", "你好，", "打扰了，", "客服你好，", "想问个事，"],
                orders, utterances, ["", "。", "！", "，谢谢", "～", "，辛苦了。"])
        ]
        rng.shuffle(rows)
        groups.append(rows)
    for batch in zip(*groups):
        for row in batch:
            yield row


def read_rows(path=None, seed=42):
    if path is None:
        return list(samples(seed))[:10000]
    rows = []
    with Path(path).open(encoding="utf-8-sig") as fp:
        for line in fp:
            row = json.loads(line)
            msg = row["message"]
            if not isinstance(msg, str) or not 0 < len(msg.strip()) <= 800 or row["intent"] not in LABELS:
                raise ValueError(f"Invalid training row {len(rows)+1}")
            rows.append(row)
    if not rows:
        raise ValueError("Empty training set")
    random.Random(seed).shuffle(rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=Path("runtime/train.jsonl"))
    p.add_argument("--holdout", type=Path, default=Path("runtime/holdout.jsonl"))
    args = p.parse_args()
    if args.output.resolve() == args.holdout.resolve():
        p.error("Training and evaluation outputs must be different")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out:
        for sample in read_rows():
            out.write(json.dumps(sample, ensure_ascii=False) + "\n")
    args.holdout.parent.mkdir(parents=True, exist_ok=True)
    with args.holdout.open("w", encoding="utf-8") as out:
        for intent, msg in HOLDOUT.items():
            out.write(json.dumps({"message": msg, "intent": intent}, ensure_ascii=False) + "\n")
    print(f"train: {args.output}, evaluation: {args.holdout}")
