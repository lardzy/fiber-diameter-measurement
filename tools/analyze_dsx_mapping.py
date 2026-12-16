"""Offline seven-image mapping experiment. Does not communicate with a device."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fdm.dsx.mapping_io import analyze_mapping_input, publish_mapping_report, write_mapping_template


def main():
    parser = argparse.ArgumentParser(description="DSX 七张二维图的坐标映射分析；不控制设备、不写采集参数")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--template", type=Path, help="写出不可直接执行的空白 JSON 模板")
    actions.add_argument("--input", type=Path, help="已填写、含真实源图 SHA 的七图实验清单")
    parser.add_argument("--output", type=Path, help="新建 JSON 分析报告；拒绝覆盖已有文件")
    args = parser.parse_args()
    if args.template:
        if args.output:
            parser.error("--template 不需要 --output")
        print(write_mapping_template(args.template))
        return 0
    if args.output is None:
        parser.error("--input 需要 --output")
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("报告已存在，不覆盖")
    report = analyze_mapping_input(args.input)
    publish_mapping_report(report, output)
    print(output)
    print("映射验证：" + ("通过" if report["result"]["mapping_validation_passed"] else "未通过；查看逐对失败原因"))
    print("映射分析报告已保存；未发送设备命令或写入采集设置。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
