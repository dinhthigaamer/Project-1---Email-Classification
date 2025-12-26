import matplotlib.pyplot as plt
from dataset import DATASET
import pickle
import re
import pandas as pd
from pathlib import Path
from collections import Counter

_DATASET_ROOT_ = Path("..") / "emailspam"


def email_statistics(df: pd.DataFrame, text_col="text", label_col=None):
    """
    Thống kê dữ liệu email cho tiền xử lý NLP

    Parameters:
        df (pd.DataFrame): dataframe chứa email
        text_col (str): tên cột chứa nội dung email
        label_col (str|None): tên cột nhãn (spam/ham), nếu có

    Returns:
        dict: các thống kê chính
    """

    stats = {}

    texts = df[text_col].fillna("")
    length = [len(text) for text in texts]

    stats["num_emails"] = len(df)
    stats["avg_words"] = sum(length) / len(length)
    stats["max_words"] = max(length)
    stats["min_words"] = min(length)

    # # ===== Thống kê cơ bản =====
    # stats["num_emails"] = len(df)
    # stats["avg_chars"] = texts.str.len().mean()
    # stats["avg_words"] = texts.str.split().str.len().mean()
    # stats["max_words"] = texts.str.split().str.len().max()
    # stats["min_words"] = texts.str.split().str.len().min()

    # # ===== Token & vocabulary =====
    # all_words = []
    # for text in texts:
    #     words = re.findall(r"\b\w+\b", text.lower())
    #     all_words.extend(words)

    # stats["total_tokens"] = len(all_words)
    # stats["unique_tokens"] = len(set(all_words))
    # stats["top_10_words"] = Counter(all_words).most_common(10)

    # # ===== Email-specific features =====
    # stats["avg_urls"] = texts.apply(
    #     lambda x: len(re.findall(r"http[s]?://", x))
    # ).mean()

    # stats["avg_emails"] = texts.apply(
    #     lambda x: len(re.findall(r"\b[\w.-]+@[\w.-]+\.\w+\b", x))
    # ).mean()

    # stats["avg_caps_words"] = texts.apply(
    #     lambda x: sum(1 for w in x.split() if w.isupper())
    # ).mean()

    # stats["avg_exclamation"] = texts.str.count("!").mean()

    # # ===== Thống kê theo nhãn (nếu có) =====
    # if label_col and label_col in df.columns:
    #     label_stats = {}
    #     for label, group in df.groupby(label_col):
    #         label_texts = group[text_col].fillna("")
    #         label_stats[label] = {
    #             "count": len(group),
    #             "avg_words": label_texts.str.split().str.len().mean(),
    #             "avg_urls": label_texts.apply(
    #                 lambda x: len(re.findall(r"http[s]?://", x))
    #             ).mean(),
    #             "avg_caps": label_texts.apply(
    #                 lambda x: sum(1 for w in x.split() if w.isupper())
    #             ).mean()
    #         }
    #     stats["by_label"] = label_stats

    return stats


def draw(xaxis: list, yaxis: list):
    # print(xaxis)
    plt.plot(xaxis, yaxis)
    plt.title("My plot")
    plt.show()


def main():
    # Thống kê độ dài trước khi tiền xử lý
    # df = pd.read_csv(_DATASET_ROOT_ / (DATASET + ".csv"))

    # Sau khi tiền xử lý
    with open(DATASET + '.pickle', 'rb') as file:
        X = pickle.load(file)

    X = pd.DataFrame(X)
    X.head(10)

    stat = email_statistics(X, "text")
    for key in list(stat.keys()):
        print(key, ": ", stat[key])
    # x_axis, y_axis = email_statistics(df, "text")

    # x_axis, y_axis = statistic_length(X, "text")
    # draw(x_axis, y_axis)


if __name__ == "__main__":
    main()
