"""Training-only folders and deterministic splits for the compact model."""
from collections import defaultdict
import csv
import hashlib
import json

from data import LANGS, bank, sha
from paths import DATA_DIR, E5_DATA, ROOT

CLINC_DIGEST = "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"
CLINC_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
T5_URL = ("https://huggingface.co/google-t5/t5-small/resolve/"
          "df1b051c49625cf57a3d0d8d3863ed4d13564fe4/tokenizer.json")
T5_DIGEST = "d2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066"
SCENARIOS = {
    "alarm": "闹钟：设置、取消和查询起床提醒",
    "audio": "音量调节：声音大小、静音和扬声器",
    "calendar": "日程：会议安排、活动和预约提醒",
    "cooking": "烹饪：做饭的步骤和食材",
    "datetime": "日期时间：时区换算与当地时间",
    "email": "邮件：收发邮件、查询通讯录联系人",
    "iot": "智能家居：灯光、家电和开关控制",
    "lists": "清单：购物清单和待办列表",
    "news": "新闻：媒体头条、时事与报道",
    "play": "娱乐播放：音乐、有声书、广播节目、播客和游戏",
    "qa": "百科问答：知识、数学、词义、汇率和股票",
    "recommendation": "推荐：附近景点、电影和餐厅",
    "social": "社交媒体：发布动态、推文和关注好友",
    "takeaway": "外卖：餐馆订餐、送餐和订单",
    "transport": "交通：打车、车票、路况和火车时刻表",
    "weather": "天气：气温、降雨与气象预报",
}


def notebooks():
    libraries = defaultdict(dict)
    with (ROOT / "notebooks.tsv").open(encoding="utf-8") as source:
        for library, name, purpose, *notes in csv.reader(source, delimiter="\t"):
            title = f"{name}：{purpose}"
            if title in libraries[library] or len(notes) != 6 or len(set(notes)) != 6:
                raise ValueError(f"Invalid notebook row: {title}")
            libraries[library][title] = notes
    return list(libraries.values())


def topics(filename="topics.tsv"):
    with (ROOT / filename).open(encoding="utf-8") as source:
        return [list(dict.fromkeys([name] + words.split()))
                for name, words in csv.reader(source, delimiter="\t")]


def clinc():
    raw = (DATA_DIR / "clinc.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CLINC_DIGEST:
        raise ValueError("CLINC snapshot changed, check its source before retraining")
    return json.loads(raw)


def t5_spellings():
    raw = (DATA_DIR / "t5-tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != T5_DIGEST:
        raise ValueError("Unexpected T5 tokenizer snapshot")
    return {piece.lower() for piece, _ in json.loads(raw)["model"]["vocab"]}


def split_clinc():
    names = sorted({key for _, key in clinc()["train"]}, key=sha)
    return names[:100], names[100:125], names[125:]


def subset(groups, names, limit=65):
    return {key.replace("_", " "): sorted(set(groups[key]), key=sha)[:limit] for key in names}


def english():
    rows, train, valid, _ = bank()
    intents = defaultdict(list)
    for note, key in clinc()["train"]:
        intents[key].append(note)
    c_train, c_valid, _ = split_clinc()
    return (
        [subset(rows, train), subset(intents, c_train)],
        [subset(rows, valid), subset(intents, c_valid)],
    )


def massive(language, partition="train"):
    with (E5_DATA / "1.1/data" / f"{language}.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["partition"] == partition:
                yield row


def scenarios(partition):
    by_name = defaultdict(set)
    for row in massive("zh-CN", partition):
        by_name[row["scenario"]].add(row["utt"])
    if partition != "train":
        # Exact duplicates occur across official splits.
        trained = {row["utt"] for row in massive("zh-CN")}
        if partition == "test":
            trained.update(row["utt"] for row in massive("zh-CN", "dev"))
        for notes in by_name.values():
            notes.difference_update(trained)
    return {title: sorted(by_name[key], key=sha)[:120] for key, title in SCENARIOS.items()}


def by_intent(language):
    groups = defaultdict(set)
    for row in massive(language):
        groups[row["intent"]].add(row["utt"])
    return subset(groups, sorted(groups))


def metric_groups(books):
    for language in LANGS:
        yield from by_intent(language).values()
    for library in english()[0] + books:
        yield from library.values()
