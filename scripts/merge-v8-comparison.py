"""Merge paired X5 operator measurements and four-stream backend logs."""
import csv
import sys
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        w = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def merge(directory):
    # Reuse labels only. All timings come from the new runs.
    labels = read(Path(__file__).resolve().parents[1] / "tests/benchmark_cases.csv")
    ops = {}
    pipes = {}
    for env in ("quiet", "busy"):
        ops[env] = {r["id"]: r for r in read(directory / f"{env}-operators.csv")}
        pipes[env] = {r["id"]: r for r in read(directory / f"{env}-pipelines.csv")}
        for test in ("operators", "pipelines"):
            if "PASS" not in (directory / f"{env}-{test}.log").read_text():
                raise ValueError(f"{env}-{test} failed")
        if set(ops[env]) != {"nvGray"} | {r["测试项 ID"] for r in labels}:
            raise ValueError("Missing or unexpected operator")
    output = []
    for r in labels:
        output.append([r["测试项 ID"], r["分组"], r["算子或流程"], r["输入或操作"], r["对照类型"], r["OpenCV 对照"]])
    for item, input_name, api in [
        ("nv12", "NV12", "nv12CloseOpenToPolygons"),
        ("bgr", "BGR", "bgrCloseOpenToPolygons"),
        ("photo", "二值掩膜（合成）", "binaryCloseOpenToPolygons"),
        ("sparse", "稀疏条带", "binaryCloseOpenToPolygons"),
        ("dense", "密集条带", "binaryCloseOpenToPolygons"),
        ("s8_1x", "S8 全幅", "thresholdCloseOpenToPolygons"),
        ("f32_1x", "FP32 全幅", "thresholdCloseOpenToPolygons"),
        ("s8_4x", "S8 612×512", "thresholdCloseOpenToPolygons"),
        ("f32_4x", "FP32 612×512", "thresholdCloseOpenToPolygons"),
    ]:
        steps = "闭开 + " + ("最近邻投影 + " if item.endswith("_4x") else "") + "外轮廓 + 面积过滤 + 简化"
        if item in ("nv12", "bgr"):
            steps = "转色和 8 区间筛选 + " + steps
        elif "_" in item:
            steps = "compare + " + steps
        output.append([item, "闭开与多边形", api, input_name, "组合流程", steps])
    totals = []
    for i, m in enumerate(output):
        item = m[0]
        row = dict(zip(("ID", "分组", "v8 算子或流程", "输入或操作", "对照类型", "OpenCV 对照"), m))
        source = ops if i < len(labels) else pipes
        for env, label in (("quiet", "静态"), ("busy", "业务压测")):
            a = source[env][item]
            if int(a["n"]) != 9:
                raise ValueError(f"Unexpected sample count for {item}")
            cv = float(a["opencv_ms"])
            v8 = float(a["hc_cv_ms" if source is ops else "fused_ms"])
            row[label + " OpenCV P50 (ms)"] = f"{cv:.6f}"
            row[label + " v8 P50 (ms)"] = f"{v8:.6f}"
            same_scope = row["对照类型"] != "输出范围不同"
            row[label + " 加速比 (OpenCV/v8)"] = f"{cv/v8:.6f}" if same_scope else ""
            row[label + " 耗时降低 (%)"] = f"{(1-v8/cv)*100:.3f}" if same_scope else ""
        totals.append(row)
    write(directory / "operators.csv", totals)


def combine_streams(directory):
    rows = []
    seen = set()
    for case in read(directory / "runs.csv"):
        data = read(directory / (case["run"] + ".csv"))
        if len(data) != 1:
            raise ValueError(case)
        r = data[0]
        key = (case["path"], case["setting"], case["hz"], case["engine"])
        if key in seen or int(r["errors"]):
            raise ValueError(key)
        seen.add(key)
        for label, key_name in (("seconds", "seconds"), ("streams", "streams"), ("setting", "threads_per_stream"),
                                ("workers", "business_workers"), ("hz", "target_hz_per_stream")):
            if case[label] != r[key_name]:
                raise ValueError(case)
        target = int(case["hz"]) * int(case["streams"]) * int(case["seconds"])
        frames = int(r["frames"])
        if not frames or (target and (frames + int(r["cv_skipped"]) != target)):
            raise ValueError(case)
        if int(r["jobs"]) + int(r["biz_skipped"]) != int(case["seconds"]) * 200:
            raise ValueError(case)
        rows.append({"path": case["path"], "engine": case["engine"],
                     "scheduled": target or "", "on_time": target-int(r["cv_miss"]) if target else "",
                     "late_completed": int(r["cv_miss"])-int(r["cv_skipped"]) if target else "", **r})
    if len(rows) != 12:
        raise ValueError("Incomplete comparison")
    write(directory.parent / "streams.csv", rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    merge(root)
    combine_streams(root / "concurrent")
