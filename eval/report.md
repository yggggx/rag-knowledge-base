# RAG 评测报告

语料：2676 篇（文档 2486 / issue 190） / 28909 父块 / 82607 子块；对话模型 `THUDM/GLM-4-9B-0414`；评测题 120 道（单轮 88 / 多轮 32）；总耗时 1306s

## A. 检索消融（单轮题，章节级命中）

| 模式 | Hit Rate@5 | MRR@5 | 平均耗时 |
|---|---|---|---|
| 只用 BM25 | 44.3% | 0.292 | 310 ms |
| 只用向量 | 77.3% | 0.664 | 712 ms |
| 双路 + RRF（不重排） | 72.7% | 0.524 | 674 ms |
| 双路 + RRF + 重排 | 79.5% | 0.690 | 1144 ms |

## B. 多轮指代改写（多轮题，章节级命中）

| 条件 | Hit Rate@5 | MRR@5 |
|---|---|---|
| 不改写 | 18.8% | 0.135 |
| 只用最近几轮改写 | 68.8% | 0.612 |
| 对话摘要 + 最近几轮改写 | 62.5% | 0.552 |

## C. 完整链路答案质量

- 答案准确率（裁判打分，满分 1 / 部分正确 0.5）：**81.7%**，完全正确 80.0%（120 题，裁判调用失败 0 题）
- 章节级 Hit Rate@5：75.0%；MRR@5：0.653；文档级 Hit Rate@5：84.2%
- 关键点覆盖率：65.1%；单题端到端耗时中位数：6066 ms

### 分仓库表现

| 仓库 | 题数 | 答案准确率 | 完全正确 | 章节 Hit@5 |
|---|---|---|---|---|
| ag2ai/ag2 | 8 | 81.2% | 75.0% | 75.0% |
| chroma-core/chroma | 9 | 66.7% | 66.7% | 66.7% |
| deepset-ai/haystack | 9 | 77.8% | 77.8% | 55.6% |
| encode/httpx | 9 | 88.9% | 88.9% | 100.0% |
| fastapi/fastapi | 38 | 84.2% | 81.6% | 76.3% |
| huggingface/transformers | 9 | 88.9% | 88.9% | 66.7% |
| issues | 7 | 71.4% | 71.4% | 71.4% |
| microsoft/autogen | 11 | 81.8% | 81.8% | 90.9% |
| run-llama/llama_index | 11 | 77.3% | 72.7% | 81.8% |
| tiangolo/sqlmodel | 9 | 88.9% | 88.9% | 55.6% |

## 逐题明细

| 题号 | 仓库 | 裁判 | 命中 | 关键点 | 耗时 | 问题 |
|---|---|---|---|---|---|---|
| S01 | fastapi/fastapi | wrong | 是 | 0.00 | 5042 ms | 怎么让 FastAPI 允许来自特定端口的跨域请求？ |
| S02 | fastapi/fastapi | correct | 是 | 0.67 | 5333 ms | 我能不能在请求体里同时用 Body 和 Query 参数？ |
| S03 | fastapi/fastapi | correct | 否 | 1.00 | 7474 ms | 为什么用 uvicorn 运行脚本时 __name__ 是 '__main__' |
| S04 | fastapi/fastapi | correct | 是 | 0.67 | 7111 ms | 怎么组合多个表单模型和Form参数？ |
| S05 | fastapi/fastapi | correct | 是 | 1.00 | 6284 ms | 如何用 FastAPI 流式传输 SSE？需要设置哪些参数？ |
| S06 | fastapi/fastapi | correct | 是 | 0.67 | 4639 ms | 怎么让查询参数变成必填的？不设默认值行吗？ |
| S07 | fastapi/fastapi | correct | 是 | 1.00 | 6820 ms | 怎么用 docstring 写路径操作的描述？ |
| S08 | fastapi/fastapi | correct | 是 | 1.00 | 8469 ms | 怎么把子模型作为属性类型用在请求体里？ |
| S09 | fastapi/fastapi | correct | 是 | 0.67 | 5940 ms | 用 Form 定义表单参数时，怎么确保字段是表单形式而不是 JSON？ |
| S10 | fastapi/fastapi | wrong | 否 | 0.00 | 3032 ms | FastAPI 启动后默认监听哪个端口？ |
| S11 | fastapi/fastapi | correct | 是 | 1.00 | 6485 ms | 类作为依赖项时，为什么能被调用？ |
| S12 | fastapi/fastapi | correct | 是 | 1.00 | 6893 ms | 怎么用 Query 校验查询参数 q 的长度不超过 50？ |
| S13 | fastapi/fastapi | correct | 是 | 1.00 | 4753 ms | 怎么禁止接收额外的 Header？ |
| S14 | fastapi/fastapi | correct | 是 | 1.00 | 8370 ms | 在路径操作装饰器里加 dependencies 有什么用？ |
| S15 | fastapi/fastapi | correct | 是 | 1.00 | 7374 ms | 多个中间件的执行顺序是怎样的？先加的先执行吗？ |
| S16 | fastapi/fastapi | correct | 是 | 0.67 | 3916 ms | FastAPI 返回 201 状态码时，是不是要返回响应体？ |
| S17 | fastapi/fastapi | correct | 是 | 0.67 | 7833 ms | 如何在 Pydantic 模型中添加请求示例数据到 JSON Schema？ |
| S18 | fastapi/fastapi | correct | 是 | 0.67 | 4483 ms | 为什么 `/users/me` 必须在 `/users/{user_id}` 前 |
| S19 | fastapi/fastapi | correct | 是 | 0.67 | 3791 ms | 如果 orjson 或 ujson 安装失败，import fastapi.re |
| S20 | fastapi/fastapi | wrong | 是 | 0.00 | 3330 ms | FastAPI 的 Swagger UI 里，怎么防止 root_path 被注 |
| S21 | fastapi/fastapi | wrong | 否 | 0.33 | 6344 ms | 如何用 FastAPI 的装饰器实现自动缓存和依赖项失效？ |
| S22 | fastapi/fastapi | correct | 否 | 0.33 | 9439 ms | 怎么在FastAPI里实现跨字段验证和自定义错误提示？ |
| M01 | fastapi/fastapi | correct | 是 | 0.33 | 7008 ms | 这个怎么处理捕获的异常？ |
| M02 | fastapi/fastapi | correct | 是 | 1.00 | 4698 ms | 它必须包含哪个字段才能正确表示许可证名称？ |
| M03 | fastapi/fastapi | wrong | 是 | 0.00 | 5953 ms | 它返回的 HTTP 状态码是多少？ |
| M04 | fastapi/fastapi | correct | 是 | 0.33 | 7248 ms | 它在响应中如何处理这些值？ |
| M05 | fastapi/fastapi | correct | 是 | 0.33 | 4343 ms | 它在没有发送任何参数时会是什么值？ |
| M06 | fastapi/fastapi | correct | 是 | 0.33 | 7114 ms | 它怎么导入主模块中的 app 对象？ |
| M07 | fastapi/fastapi | partial | 否 | 0.33 | 5465 ms | 它在响应发出后会执行什么操作？ |
| M08 | fastapi/fastapi | correct | 是 | 1.00 | 8322 ms | 它在什么情况下会抛出错误？ |
| S23 | ag2ai/ag2 | correct | 是 | 0.67 | 4954 ms | 用 ag2 的 Task 时，如果我忘了调用 complete，任务会怎么结束？ |
| S24 | chroma-core/chroma | correct | 是 | 1.00 | 8442 ms | 用OpenAIEmbeddingFunction时，怎么在add时自动嵌入文档？ |
| S25 | encode/httpx | correct | 是 | 1.00 | 6210 ms | 怎么让httpx客户端所有http请求都自动跳转到https？ |
| S26 | fastapi/fastapi | correct | 是 | 1.00 | 9848 ms | 在用FastAPI测试时，怎么把Pydantic模型转成JSON发给TestCl |
| S27 | issues | correct | 是 | 0.67 | 6671 ms | 为什么 debug=True 时 ResponseValidationError |
| S28 | microsoft/autogen | correct | 是 | 1.00 | 5641 ms | ReviewMsg 是怎么触发的？什么时候会发给 Coder Agent？ |
| S29 | run-llama/llama_index | correct | 是 | 1.00 | 5181 ms | 怎么在开发时让 LlamaIndex 生成详细日志？ |
| S30 | tiangolo/sqlmodel | correct | 是 | 0.67 | 5037 ms | 用 SQLModel 写代码时，运行示例能帮我们学到什么？ |
| S31 | ag2ai/ag2 | partial | 否 | 0.67 | 11515 ms | 怎么配置使用Ollama模型？需要装什么包？ |
| S32 | chroma-core/chroma | correct | 是 | 1.00 | 9243 ms | 用chroma删除数据时，怎么按chapter字段等于20的条件删？ |
| S33 | encode/httpx | correct | 是 | 0.67 | 7280 ms | 用httpx的Client上传表单时，怎么设置SSL配置？ |
| S34 | fastapi/fastapi | correct | 否 | 0.67 | 4924 ms | 用Uvicorn部署FastAPI时，怎么实现多个工作进程？ |
| S35 | huggingface/transformers | correct | 是 | 1.00 | 11590 ms | 用MiMo-V2-Flash模型时，怎么用apply_chat_template |
| S36 | issues | wrong | 否 | 0.00 | 3538 ms | 用FastAPI的APIRouter时，为什么include后路由缓存会漏掉很多 |
| S37 | microsoft/autogen | correct | 是 | 1.00 | 7264 ms | 如何设置 gRPC 的最大消息发送和接收长度？ |
| S38 | run-llama/llama_index | correct | 是 | 1.00 | 6689 ms | 怎么用generate_question_context_pairs生成评估数据 |
| S39 | tiangolo/sqlmodel | wrong | 是 | 0.00 | 3978 ms | 用SQLModel更新英雄的团队ID时，执行了几次数据库操作？ |
| S40 | ag2ai/ag2 | correct | 是 | 1.00 | 4836 ms | 从 Classic 迁移到 AG2 时，怎么把工具返回的下个 Agent 手动指 |
| S41 | chroma-core/chroma | wrong | 否 | 0.00 | 3917 ms | 用Rust客户端往Chroma添加文档时，怎么传入向量和文本？ |
| S42 | deepset-ai/haystack | correct | 是 | 1.00 | 6560 ms | 使用 TokenBudgetHook 时，如果 token 超出了 max_to |
| S43 | encode/httpx | correct | 是 | 1.00 | 4977 ms | 用 async with 开启 httpx.AsyncClient 时，会不会影 |
| S44 | fastapi/fastapi | correct | 是 | 1.00 | 6456 ms | 在 FastAPI 中怎么用 openapi_examples 给 Query  |
| S45 | huggingface/transformers | correct | 是 | 0.33 | 5609 ms | LiLT 是怎么实现跨语言文档理解的？ |
| S46 | issues | correct | 是 | 0.67 | 5685 ms | 使用jsonable_encoder时，为什么dict里的Pydantic模型不 |
| S47 | microsoft/autogen | correct | 是 | 1.00 | 5781 ms | 怎么找AutoGen的社区扩展和第三方工具集成？ |
| S48 | run-llama/llama_index | correct | 是 | 1.00 | 4937 ms | 使用llama_index的AgentCoreBrowserToolSpec时， |
| S49 | tiangolo/sqlmodel | correct | 否 | 1.00 | 4866 ms | 使用SQLModel时，如果用SET NULL删除团队，英雄表中team_id为 |
| S50 | chroma-core/chroma | correct | 否 | 0.33 | 6116 ms | 如何用$and组合多个过滤条件？ |
| S51 | deepset-ai/haystack | correct | 否 | 0.67 | 12331 ms | 使用Haystack时，怎么让多个工具共享数据？ |
| S52 | encode/httpx | correct | 是 | 1.00 | 6321 ms | 怎么在httpx里启用HTTP/2？需要装什么包？ |
| S53 | fastapi/fastapi | correct | 是 | 1.00 | 5174 ms | 在 FastAPI 里用 data.items() 获取随机条目时，为什么能用  |
| S54 | huggingface/transformers | correct | 是 | 0.33 | 5730 ms | 使用Continuous batching时，Chunked prefill怎么 |
| S55 | issues | correct | 是 | 0.67 | 3754 ms | 如果翻译验证失败3次，FastAPI 会还是写入磁盘吗？ |
| S56 | microsoft/autogen | wrong | 是 | 0.67 | 5970 ms | 使用 autogen 时，如何用 SocietyOfMindAgent 实现多  |
| S57 | run-llama/llama_index | correct | 是 | 0.33 | 4583 ms | 用 asyncio.to_thread 跑同步代码会不会让事件循环卡住？ |
| S58 | tiangolo/sqlmodel | correct | 否 | 0.67 | 5732 ms | 用 DB Browser for SQLite 怎么新建一个 database. |
| S59 | ag2ai/ag2 | correct | 是 | 1.00 | 9135 ms | 安装 ag2 和 tenki 时，怎么指定 Anthropic 模型支持？ |
| S60 | chroma-core/chroma | correct | 是 | 1.00 | 8918 ms | 创建 Collection 时怎么加 metadata？ |
| S61 | deepset-ai/haystack | correct | 是 | 0.33 | 6618 ms | 使用MarkdownHeaderSplitter时，怎么处理带缩进的标题？ |
| S62 | encode/httpx | correct | 是 | 1.00 | 5665 ms | 怎么用 logging 打印 httpx 的调试信息？ |
| S63 | fastapi/fastapi | correct | 否 | 0.67 | 4708 ms | FastAPI 生成的 API 文档除了 Swagger 还有什么替代方案？ |
| S64 | huggingface/transformers | correct | 是 | 1.00 | 7620 ms | 用GraniteDocling处理整页文档时，怎么用pipeline设置max_ |
| S65 | issues | correct | 是 | 0.67 | 5824 ms | 在 debug 模式下，FastAPI 返回的错误信息会不会泄露源码文件路径？ |
| S66 | microsoft/autogen | correct | 是 | 1.00 | 5105 ms | 在Windows上运行autogenstudio时，应该用什么命令启动UI？ |
| S67 | run-llama/llama_index | correct | 是 | 1.00 | 5789 ms | 使用llama_index时，chat mode里的simple和react有什 |
| S68 | tiangolo/sqlmodel | correct | 是 | 0.33 | 5484 ms | 用SQLModel更新数据时，怎么知道每行代码的作用？ |
| M09 | microsoft/autogen | wrong | 是 | 0.00 | 5030 ms | 这个功能支持哪些扩展的发现和创建？ |
| M10 | tiangolo/sqlmodel | correct | 是 | 0.67 | 8470 ms | 这个在多端如何实现？ |
| M11 | deepset-ai/haystack | correct | 是 | 0.00 | 4607 ms | 它默认会考虑所有检索到的文档吗？ |
| M12 | issues | correct | 是 | 0.67 | 8580 ms | 它在响应中具体泄露了什么内容？ |
| M13 | microsoft/autogen | correct | 是 | 0.67 | 8419 ms | 它在恢复聊天时还能继续使用吗？ |
| M14 | tiangolo/sqlmodel | correct | 否 | 0.33 | 5725 ms | 它如何帮助减少代码重复？ |
| M15 | ag2ai/ag2 | correct | 是 | 0.67 | 6625 ms | 这个按钮在不同部署中如何保持一致？ |
| M16 | chroma-core/chroma | wrong | 是 | 0.00 | 6083 ms | 这个命令支持指定数据库路径吗？ |
| M17 | deepset-ai/haystack | wrong | 否 | 0.00 | 5526 ms | 这个工具调用的名称是什么？ |
| M18 | encode/httpx | wrong | 是 | 0.67 | 5390 ms | 这个配置会代理所有子域名的请求吗？ |
| M19 | huggingface/transformers | wrong | 否 | 0.00 | 3038 ms | 它是什么类型的对象？ |
| M20 | issues | wrong | 否 | 0.00 | 5497 ms | 这个操作具体在哪个文件的哪一行？ |
| M21 | microsoft/autogen | correct | 是 | 0.33 | 3807 ms | 这个组会如何处理消息的打印？ |
| M22 | run-llama/llama_index | correct | 是 | 0.33 | 5291 ms | 它在检索时如何处理关系路径？ |
| M23 | tiangolo/sqlmodel | correct | 否 | 0.33 | 5360 ms | 它在数据库中是如何被刷新的？ |
| M24 | chroma-core/chroma | wrong | 否 | 0.00 | 4137 ms | 它在推荐系统中表现如何？ |
| M25 | encode/httpx | correct | 是 | 0.33 | 11291 ms | 它在处理响应时如何实现逐块读取？ |
| M26 | fastapi/fastapi | partial | 否 | 1.00 | 6092 ms | 它有哪些属性可以用来获取文件信息？ |
| M27 | huggingface/transformers | correct | 否 | 0.67 | 6953 ms | 它在处理多语言输入时如何工作？ |
| M28 | run-llama/llama_index | wrong | 否 | 0.00 | 6066 ms | 它支持哪些后端和量化优化？ |
| S69 | deepset-ai/haystack | correct | 是 | 1.00 | 11367 ms | 用 SentenceTransformersDocumentImageEmbed |
| S70 | deepset-ai/haystack | correct | 否 | 0.67 | 6558 ms | 用InMemoryEmbeddingRetriever时，query_pipel |
| S71 | ag2ai/ag2 | correct | 是 | 1.00 | 10496 ms | 如果我用@modelcontextprotocol/ext-apps的App S |
| S72 | ag2ai/ag2 | correct | 是 | 0.67 | 6070 ms | 使用 Watch 时，调用 arm() 会有什么影响？ |
| S73 | chroma-core/chroma | correct | 是 | 1.00 | 15339 ms | 在Chroma里怎么用$nin排除多个值？ |
| S74 | deepset-ai/haystack | wrong | 否 | 0.33 | 4234 ms | 使用ChromaEmbeddingRetriever时，需要安装什么Python |
| S75 | encode/httpx | correct | 是 | 1.00 | 4471 ms | httpx 的 Client 和请求级别配置冲突时，headers 会怎样合并？ |
| S76 | fastapi/fastapi | correct | 是 | 1.00 | 6669 ms | 用uv安装fastapi[all]会自动装pydantic-settings吗？ |
| S77 | huggingface/transformers | correct | 是 | 0.67 | 5555 ms | 注册自定义的pair-classification pipeline时，需要指定 |
| S78 | microsoft/autogen | correct | 是 | 1.00 | 7719 ms | 用 GrpcWorkerAgentRuntime 创建实例时，怎么自定义 gRP |
| S79 | run-llama/llama_index | correct | 是 | 0.67 | 7061 ms | 如何用llama_index自动生成评估数据集？ |
| S80 | tiangolo/sqlmodel | correct | 是 | 1.00 | 7592 ms | 用 SQLModel 和 FastAPI 做关系型数据模型时，response_ |
| S81 | ag2ai/ag2 | wrong | 否 | 0.33 | 6411 ms | 在使用 ag2 时，怎么设置轮询顺序？ |
| S82 | chroma-core/chroma | correct | 是 | 0.75 | 5350 ms | 在使用Chroma时，如何用逻辑或操作符查询颜色为红色或蓝色的文档？ |
| S83 | deepset-ai/haystack | correct | 是 | 0.67 | 5116 ms | 用 EmbeddingBasedDocumentSplitter 时需要装哪个包 |
| S84 | encode/httpx | correct | 是 | 1.00 | 8486 ms | 用httpx客户端开启字符集自动检测后，响应的encoding会怎么确定？ |
| S85 | fastapi/fastapi | correct | 否 | 1.00 | 6865 ms | 用fastapi dev启动时，怎么指定main.py里的app对象？ |
| S86 | huggingface/transformers | correct | 否 | 0.33 | 11000 ms | 用Ministral3模型时，怎么把图片和文字一起输入？ |
| S87 | microsoft/autogen | correct | 是 | 1.00 | 5312 ms | 从 v0.2 升级到 v0.4 后，GPTAssistantAgent 被替换成 |
| S88 | run-llama/llama_index | wrong | 是 | 0.00 | 5472 ms | 在用llama_index开发时，是先做端到端评估还是组件评估更合适？ |
| M29 | run-llama/llama_index | correct | 是 | 0.67 | 6036 ms | 它支持哪些选项？ |
| M30 | huggingface/transformers | correct | 是 | 0.67 | 7642 ms | 它如何实现对视频内容的特征提取？ |
| M31 | microsoft/autogen | correct | 否 | 0.67 | 12109 ms | 它在每次用户请求时如何启动？ |
| M32 | run-llama/llama_index | partial | 否 | 1.00 | 6504 ms | 它能处理哪些操作？ |

## 多轮题改写后的查询

- M01：如何处理在带有 yield 的依赖中捕获的异常
- M02：OpenAPI 规范 license_info 字段 必须包含哪个字段 才能正确表示许可证名称
- M03：UnicornException 返回的 HTTP 状态码是多少
- M04：在FastAPI中如何处理响应中的重复请求头值
- M05：在 FastAPI 中声明一个可选的查询参数模型时，如果没有发送任何参数，它的值会是什么
- M06：在 FastAPI 测试中，如何导入主模块中的 app 对象？
- M07：BackgroundTasks 在 FastAPI 响应发出后执行什么操作
- M08：FastAPI 在什么情况下对前端构建目录缺失会抛出错误
- M09：autogen-ext[openai] 支持哪些扩展的发现和创建
- M10：在 SQLModel 中，如何使用 Field(ondelete="CASCADE") 设置级联删除
- M11：DocumentRecallEvaluator 默认会考虑所有检索到的文档吗
- M12：在 FastAPI 中，当 debug 模式开启且响应验证失败时，会泄露哪些内容
- M13：autogen group_chat run_stream 方法 恢复聊天 继续使用
- M14：ModelX 如何帮助减少代码重复
- M15：@a2ui_action 按钮在不同部署中如何保持一致
- M16：chroma copy --from-cloud 命令 支持指定数据库路径吗
- M17：这个工具调用的名称是什么？
- M18：配置 httpx 代理所有指向 example.com 域名的请求 会代理所有子域名的请求吗
- M19：train_ds[0]["image"]是什么类型的对象
- M20：这个操作具体在哪个文件的哪一行
- M21：autogen v0.4 RoundRobinGroupChat 如何处理消息打印
- M22：LLMSynonymRetriever 检索时如何处理关系路径
- M23：SQLModel 中如何刷新数据库中的数据
- M24：欧几里得距离 在推荐系统中的表现
- M25：在httpx中如何使用AsyncClient.stream()方法逐块读取响应内容
- M26：UploadFile 有哪些属性可以用来获取文件信息
- M27：X-MOD 模型在处理多语言输入时如何工作
- M28：BAAI/bge-small-en-v1.5 支持哪些后端和量化优化
- M29：RetrieverQueryEngine.from_args 方法支持哪些 response_mode 选项
- M30：X-CLIP方法如何实现对视频内容的特征提取
- M31：autogen v0.2 中 tool_caller 和 tool_executor 在每次用户请求时如何启动
- M32：FunctionAgent 类能处理哪些操作
