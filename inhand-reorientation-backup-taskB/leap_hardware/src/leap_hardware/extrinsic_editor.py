"""Read and safely update a hand-eye calibration without losing YAML comments."""

from datetime import datetime
import math
import os
from pathlib import Path
import shutil
import tempfile

import yaml


KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw")


def load_calibration(text):
    document = yaml.safe_load(text)
    if not isinstance(document, dict) or not isinstance(document.get("parameters"), dict):
        raise ValueError("外参文件缺少 parameters")
    params = document["parameters"]
    if params.get("eye_on_hand") is not False:
        raise ValueError("此工具只支持固定相机（eye_on_hand: false）")
    parent = str(params.get("robot_base_frame", "")).lstrip("/")
    child = str(params.get("tracking_base_frame", "")).lstrip("/")
    if not parent or not child or parent == child:
        raise ValueError("外参坐标系无效")
    values = document.get("transformation", {})
    try:
        pose = {key: float(values[key]) for key in KEYS}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("外参必须包含有效的 x、y、z 和四元数") from exc
    if not all(math.isfinite(value) for value in pose.values()):
        raise ValueError("外参不能包含无穷大或 NaN")
    norm = math.sqrt(sum(pose[key] ** 2 for key in ("qx", "qy", "qz", "qw")))
    if norm < 1e-9:
        raise ValueError("旋转四元数不能为零")
    for key in ("qx", "qy", "qz", "qw"):
        pose[key] /= norm
    return parent, child, pose


def update_yaml_text(text, pose):
    """Replace only seven scalar values; leave all other text/comments intact."""
    root = yaml.compose(text)
    if not isinstance(root, yaml.MappingNode):
        raise ValueError("外参 YAML 不是映射")
    transforms = [value for key, value in root.value if key.value == "transformation"]
    if len(transforms) != 1 or not isinstance(transforms[0], yaml.MappingNode):
        raise ValueError("外参 YAML 必须有一个 transformation")
    fields = {}
    for key, value in transforms[0].value:
        if key.value in KEYS:
            if key.value in fields or not isinstance(value, yaml.ScalarNode):
                raise ValueError("外参字段重复或不是数值: {}".format(key.value))
            fields[key.value] = value
    if set(fields) != set(KEYS):
        raise ValueError("外参文件缺少需要保存的字段")
    edits = []
    for key in KEYS:
        number = float(pose[key])
        if not math.isfinite(number):
            raise ValueError("不能保存无效数值")
        node = fields[key]
        edits.append((node.start_mark.index, node.end_mark.index, "{:.12g}".format(number)))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    load_calibration(text)
    return text


def save_calibration(path, expected_text, pose):
    """Back up and atomically update the file, unless it changed externally."""
    path = Path(path).expanduser()
    current = path.read_text(encoding="utf-8")
    if current != expected_text:
        raise RuntimeError("外参文件已在其他地方修改；请先点击重新载入")
    updated = update_yaml_text(current, pose)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    backup = path.with_name(path.stem + ".before_edit_" + stamp + path.suffix)
    temporary = None
    try:
        shutil.copy2(str(path), str(backup))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                         prefix=".extrinsic_", delete=False) as stream:
            temporary = stream.name
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, path.stat().st_mode & 0o777)
        if path.read_text(encoding="utf-8") != expected_text:
            raise RuntimeError("保存期间文件被其他程序修改，请重新载入")
        os.replace(temporary, str(path))
        temporary = None
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return updated, str(backup)
