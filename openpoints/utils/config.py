import hashlib
import json
import os
from ast import literal_eval
from typing import Any, Dict, List, Tuple, Union
from multimethod import multimethod
import yaml
import logging 


def print_args(args, printer=logging.info):
    printer("==========       args      =============")
    for arg, content in args.__dict__.items():
        printer("{}:{}".format(arg, content))
    printer("==========     args END    =============")


class EasyConfig(dict):
    def __getattr__(self, key: str) -> Any:
        if key not in self:
            raise AttributeError(key)
        return self[key]

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, key: str) -> None:
        del self[key]

    def load(self, fpath: str, *, recursive: bool = False) -> None:
        """load cfg from yaml

        Args:
            fpath (str): path to the yaml file
            recursive (bool, optional): recursily load its parent defaul yaml files. Defaults to False.
        """
        if not os.path.exists(fpath):
            raise FileNotFoundError(fpath)
        fpaths = [fpath]
        if recursive:
            extension = os.path.splitext(fpath)[1]
            while os.path.dirname(fpath) != fpath:
                fpath = os.path.dirname(fpath)
                fpaths.append(os.path.join(fpath, 'default' + extension))
        # ==== 修改开始 ====
        # 尝试使用 UTF-8 编码打开文件
        for fpath in reversed(fpaths):
            if os.path.exists(fpath):
                try:
                    # 首先尝试 UTF-8 编码
                    with open(fpath, 'r', encoding='utf-8') as f:
                        self.update(yaml.safe_load(f))
                except UnicodeDecodeError:
                    # 如果 UTF-8 失败，尝试 GBK（中文系统常见编码）
                    try:
                        with open(fpath, 'r', encoding='gbk') as f:
                            self.update(yaml.safe_load(f))
                    except UnicodeDecodeError:
                        # 最后尝试 ISO-8859-1（更通用的编码）
                        with open(fpath, 'r', encoding='iso-8859-1') as f:
                            self.update(yaml.safe_load(f))
        # ==== 修改结束 ====

    def reload(self, fpath: str, *, recursive: bool = False) -> None:
        self.clear()
        self.load(fpath, recursive=recursive)

    # mutimethod makes python supports function overloading
    @multimethod
    def update(self, other: Dict) -> None:
        for key, value in other.items():
            if isinstance(value, dict):
                if key not in self or not isinstance(self[key], EasyConfig):
                    self[key] = EasyConfig()
                # recursively update
                self[key].update(value)
            else:
                self[key] = value

    @multimethod
    def update(self, opts: Union[List, Tuple]) -> None:
        index = 0
        while index < len(opts):
            opt = opts[index]
            if opt.startswith('--'):
                opt = opt[2:]
            if '=' in opt:
                key, value = opt.split('=', 1)
                index += 1
            else:
                key, value = opt, opts[index + 1]
                index += 2
            current = self
            subkeys = key.split('.')
            try:
                value = literal_eval(value)
            except:
                pass
            for subkey in subkeys[:-1]:
                current = current.setdefault(subkey, EasyConfig())
            current[subkeys[-1]] = value

    def dict(self) -> Dict[str, Any]:
        configs = dict()
        for key, value in self.items():
            if isinstance(value, EasyConfig):
                value = value.dict()
            configs[key] = value
        return configs

    def hash(self) -> str:
        buffer = json.dumps(self.dict(), sort_keys=True)
        return hashlib.sha256(buffer.encode()).hexdigest()

    def __str__(self) -> str:
        """
        Robust string representation for EasyConfig.

        - Nested EasyConfig: print key: then indented block of nested content.
        - Other values: serialize safely using json.dumps(..., default=str).
        """
        lines: List[str] = []

        for key, value in self.items():
            if isinstance(value, EasyConfig):
                # For nested EasyConfig, recursively get its string and indent
                nested_str = str(value)
                lines.append(f"{key}:")
                nested_lines = nested_str.splitlines()
                for nl in nested_lines:
                    lines.append("  " + nl)
            else:
                # Safely convert value to a readable string
                try:
                    # json.dumps handles many built-ins (lists, dicts, ints, floats)
                    value_str = json.dumps(value, ensure_ascii=False, default=str)
                except Exception:
                    try:
                        value_str = str(value)
                    except Exception:
                        value_str = repr(value)
                lines.append(f"{key}: {value_str}")

        return "\n".join(lines)