#!/usr/bin/python3
"""Update the common check and rotation reset XY targets, in millimeters."""

import argparse
import math
import os
from pathlib import Path
import tempfile

import rospkg
import yaml


def mapping_value(mapping, name):
    if not isinstance(mapping, yaml.MappingNode):
        raise ValueError("配置结构无效，无法找到 {}".format(name))
    matches = [value for key, value in mapping.value if key.value == name]
    if len(matches) != 1:
        raise ValueError("配置必须包含且只包含一个 {}".format(name))
    return matches[0]


def update_yaml(text, x_mm, y_mm):
    if not math.isfinite(x_mm) or not math.isfinite(y_mm):
        raise ValueError("位置必须是有限数值")
    root = yaml.compose(text)
    check = mapping_value(root, "object_center_pos")
    rotate = mapping_value(mapping_value(root, "reset_object_pos"), "rot")
    edits = {}
    for name, sequence in (("object_center_pos", check), ("reset_object_pos.rot", rotate)):
        if not isinstance(sequence, yaml.SequenceNode) or len(sequence.value) < 3:
            raise ValueError("{} 必须包含 X、Y、Z 三个数值".format(name))
        for node, value in zip(sequence.value[:2], (x_mm / 1000.0, y_mm / 1000.0)):
            if not isinstance(node, yaml.ScalarNode):
                raise ValueError("{} 的 X、Y 必须是数值".format(name))
            float(node.value)
            edits[(node.start_mark.index, node.end_mark.index)] = format(value, ".12g")
    # Aliases share the same nodes. Deduplicate edits to preserve their anchors.
    for (start, end), value in sorted(edits.items(), reverse=True):
        text = text[:start] + value + text[end:]
    result = yaml.safe_load(text)
    expected = (x_mm / 1000.0, y_mm / 1000.0)
    for values in (result["object_center_pos"], result["reset_object_pos"]["rot"]):
        if any(not math.isclose(float(actual), wanted, abs_tol=1e-12)
               for actual, wanted in zip(values[:2], expected)):
            raise ValueError("配置校验失败，文件未修改")
    return text


def set_target(path, x_mm, y_mm):
    path = Path(path).expanduser()
    before = path.read_text(encoding="utf-8")
    after = update_yaml(before, x_mm, y_mm)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix=".task_target_", delete=False) as stream:
            temporary = stream.name
            stream.write(after)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, path.stat().st_mode & 0o777)
        if path.read_text(encoding="utf-8") != before:
            raise RuntimeError("文件已被其他程序修改，请重试")
        os.replace(temporary, str(path))
        temporary = None
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def main():
    default = Path(rospkg.RosPack().get_path("leap_task_B")) / "config" / "taskB_XL.yaml"
    parser = argparse.ArgumentParser(description="设置统一检查位置和旋转复位位置，坐标单位为毫米。")
    parser.add_argument("x_mm", type=float, help="世界坐标 X，单位毫米")
    parser.add_argument("y_mm", type=float, help="世界坐标 Y，单位毫米")
    parser.add_argument("--config", default=str(default), help="配置文件路径")
    args = parser.parse_args()
    try:
        set_target(args.config, args.x_mm, args.y_mm)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(2, "设置失败：{}\n".format(exc))
    print("检查位置和旋转复位目标：({:g}, {:g}) mm".format(args.x_mm, args.y_mm))
    print("已写入 {}；请重启 agent_hw.py 和 taskB_highlevel.py。".format(args.config))


if __name__ == "__main__":
    main()
