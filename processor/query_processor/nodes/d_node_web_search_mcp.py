import asyncio
import json

from agents.mcp import MCPServerStreamableHttp

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState


class NodeWebSearchMcp(NodeBase):
    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑
        """
        print("联网搜索 is running ...")
        # 1 参数声明
        query = state["rewritten_query"]
        docs = []

        # 2 调用mcp服务
        result = asyncio.run(self._mcp_call(query))  # 异步函数调用
        # print("-------------------------------------")
        # print(result)
        # print("-------------------------------------")

        # 3 解析结果
        json_text = result.content[0].text
        json_obj = json.loads(json_text)
        pages = json_obj["pages"]
        for page in pages:
            snippet = (page.get("snippet") or "").strip()
            url = (page.get("url") or "").strip()
            title = (page.get("title") or "").strip()
            docs.append(
                {
                    "url": url,
                    "title": title,
                    "snippet": snippet,
                }
            )

        # return state
        return {"web_search_docs": docs}

    # 步骤2mcp工具
    async def _mcp_call(self, query):
        # 步骤2 1mcp客户端
        search_mcp_tool = MCPServerStreamableHttp(
            name="search_mcp",
            cache_tools_list=True,
            max_retry_attempts=3,
            params={
                "url": mcp_config.mcp_base_url,
                "timeout": 10,
                "headers": {
                    "Authorization": f"Bearer {mcp_config.api_key}",
                }
            }
        )

        # 步骤2 2链接
        await search_mcp_tool.connect()

        # 步骤2 3搜索
        result = await search_mcp_tool.call_tool(
            tool_name="bailian_web_search",
            arguments={"query": query, "count": 3},
        )
        await search_mcp_tool.cleanup()

        return result


if __name__ == "__main__":
    node = NodeWebSearchMcp()
    init_state = {
        "rewritten_query": "黑神话悟空的通关攻略"
    }
    response = node.process(init_state)
    print(response)