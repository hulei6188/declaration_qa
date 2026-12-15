"""将钉钉 BlockElement / InlineElement 转为可检索 Markdown，不访问块中的链接。"""

from __future__ import annotations

from collections import Counter

from enterprise_kb_agent.indexing.sync.dingtalk_client import DingTalkError


class DingTalkBlockRenderer:
    def __init__(self, *, max_blocks: int = 10000, max_chars: int = 4_000_000):
        self.max_blocks = max_blocks
        self.max_chars = max_chars
        self.count = 0
        self.characters = 0
        self.unsupported: Counter[str] = Counter()

    def _visit(self, node, depth):
        self.count += 1
        if self.count > self.max_blocks or depth > 32 or not isinstance(node, dict):
            raise DingTalkError("钉钉文档块结构异常或超过大小/嵌套限制")

    def _text(self, value) -> str:
        if not isinstance(value, str):
            raise DingTalkError("钉钉文档文本字段无效")
        self.characters += len(value)
        if self.characters > self.max_chars:
            raise DingTalkError("钉钉文档正文超过大小限制")
        return value.replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def _children(node) -> list:
        children = node.get("children", [])
        if not isinstance(children, list):
            raise DingTalkError("钉钉文档子块列表无效")
        return children

    def _inline(self, node: dict, depth: int) -> str:
        self._visit(node, depth)
        kind = node.get("elementType", "text" if "text" in node else "Undefined")
        properties = node.get("properties", node)
        if not isinstance(properties, dict):
            raise DingTalkError("钉钉行内元素属性无效")
        if kind == "text":
            return self._text(properties.get("text", ""))
        if kind == "link":
            return "".join(self._inline(child, depth + 1) for child in self._children(node))
        if kind == "sticker":
            return ""
        self.unsupported[str(kind)[:80]] += 1
        return ""

    def _table(self, node: dict, value: dict, depth: int) -> str:
        cells = value.get("cells")
        if cells is not None:
            if not isinstance(cells, list) or any(not isinstance(row, list) for row in cells):
                raise DingTalkError("钉钉表格单元格格式异常")
            if sum(len(row) for row in cells) + self.count > self.max_blocks:
                raise DingTalkError("钉钉表格超过单元格数量限制")
            rows = [[self._text(cell) for cell in row] for row in cells]
            self.count += sum(len(row) for row in rows)
        else:
            rows = []
            for row in self._children(node):
                self._visit(row, depth + 1)
                if row.get("blockType") != "tableRow":
                    raise DingTalkError("钉钉表格行结构异常")
                values = []
                for cell in self._children(row):
                    self._visit(cell, depth + 2)
                    if cell.get("blockType") != "tableCell":
                        raise DingTalkError("钉钉表格单元格结构异常")
                    values.append("\n".join(self._block(child, depth + 3) for child in self._children(cell)))
                rows.append(values)
        width = max((len(row) for row in rows), default=0)
        if (value.get("rolSize", len(rows)) != len(rows) or value.get("colSize", width) != width
                or any(len(row) != width for row in rows)):
            raise DingTalkError("钉钉表格数据不完整")
        if not rows or not width:
            return ""
        def line(row):
            return "| " + " | ".join(cell.replace("|", "\\|").replace("\n", "<br>") for cell in row) + " |"
        return "\n".join([line(rows[0]), line(["---"] * width), *(line(row) for row in rows[1:])])

    def _block(self, node: dict, depth: int) -> str:
        self._visit(node, depth)
        kind = node.get("blockType")
        if not isinstance(kind, str):
            raise DingTalkError("钉钉文档缺少块类型")
        value = node.get(kind, {})
        if not isinstance(value, dict):
            raise DingTalkError("钉钉文档块属性无效")
        if kind in {"callout", "columns"}:
            return "\n\n".join(self._block(child, depth + 1) for child in self._children(node))
        if kind == "table":
            return self._table(node, value, depth)
        if kind in {"paragraph", "heading", "blockquote", "orderedList", "unorderedList"}:
            children = self._children(node)
            text = "".join(self._inline(child, depth + 1) for child in children) if children else self._text(value.get("text", ""))
            if children and not text and value.get("text"):
                text = self._text(value["text"])
            if kind == "heading":
                level = value.get("level", 1)
                if type(level) is not int or not 1 <= level <= 6:
                    raise DingTalkError("钉钉标题层级无效")
                return "#" * level + " " + text
            if kind == "blockquote":
                return "\n".join("> " + line for line in text.splitlines())
            if kind in {"orderedList", "unorderedList"}:
                list_properties = value.get("list", {})
                if not isinstance(list_properties, dict):
                    raise DingTalkError("钉钉列表属性无效")
                level = list_properties.get("level", 0)
                if type(level) is not int or not 0 <= level <= 32:
                    raise DingTalkError("钉钉列表层级无效")
                return "  " * level + ("1. " if kind == "orderedList" else "- ") + text
            return text
        self.unsupported[kind[:80]] += 1
        return ""

    def render(self, blocks: list) -> str:
        if not isinstance(blocks, list):
            raise DingTalkError("钉钉文档块列表无效")
        ids = [block.get("id") for block in blocks if isinstance(block, dict) and block.get("id")]
        if any(not isinstance(item, str) for item in ids) or len(set(ids)) != len(ids):
            raise DingTalkError("钉钉文档包含重复或无效块 ID")
        text = "\n\n".join(part for block in blocks if (part := self._block(block, 0))).strip()
        if len(text) > self.max_chars:
            raise DingTalkError("钉钉文档转换结果超过大小限制")
        return text
