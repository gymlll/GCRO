# 2026-09-05 实验交接补充记录

本记录保留当前任务中用户明确作出的选择；论文方案仍是实验主线。

- 用户授权接管已有任务，完成实验运行并交付实验数据与总结；代码在本项目，
  所有大文件、运行证据和结果在 `/data/gaiyiming/gcro_tcss_revision_20260905`。
- Gate 初始 300 题。用户明确选择不确定时按原方案扩至 1000 题：原 tune-500 加
  seed-42 源序排列中未用于 tune/test 的 500 题；新 selection `gate_expanded`，
  root split `gate_dev`。tune-500 调权和 test-1000 主表保持独立。
- 用户指定辅助标注仅使用 `deepseek-v4-pro`，不使用 ChatGPT；本地 `.env` 只提供
  调用配置，不进入日志、快照或报告。辅助审查输出在独立命名空间。
- 用户接受缺少人工 KG 准确性核验作为局限。保留 2Wiki 自动 reasoning-triple
  recall/coverage、删边与加假边实验、DeepSeek 模型辅助审查。单模型判断不写成
  人工 precision、人工 κ 或已验证的真实图准确率；保留盲标材料供后续人工复核。
- 交接时真实端到端 smoke 发现 KG `tail_type=work/location` 与字段枚举不兼容。
  将 person/organization/location/work/event 这些实体子类确定性归一为 entity，
  原模型 JSON 保留。修复只处理字段类型，不新增关系事实。
- 后续 2Wiki/MuSiQue 诊断继续出现开放实体类型枚举。正式抽取因此固定使用 JSON
  schema 约束字段与枚举，并将 KG 输出上限设为 8192 token，以容纳既定最多 40 条
  triple 的完整结构。schema 不判断事实是否正确，不对最终答案执行图受限解码；
  实际抽取消耗仍逐次记录，所有早期失败诊断保留。
- 问题分析同样固定字段 schema，并服从既定 question-only 路由：选择实体的问题
  不输出 yes/no 比较形式，数值差等不支持硬比较的问题保留 comparison=null。
  合成问题的实际调用已验证实体选择、布尔比较和数值差三种情况，不使用答案标签。
- 可靠性评估先以冻结的、只见问题与保存答案的转换器形成可判断的事实陈述，
  再交独立 MiniCheck 判断证据支持度；转换过程与成本单独留证。
- 所有诊断和失败记录保留在 smoke/logs/evidence。诊断、原稿旧数值和模型辅助标签
  不混入正式 EM/F1 或人工验证结果。主报告只采用真实、完整且通过 manifest 校验的产物。
- 首次正式启动在 a00 导入预检查处终止，尚无正式数据产物或模型调用：A–C 编排把
  venv 的 Python 软链接 resolve 到基础环境，导致项目导入失败。修复为保留解释器
  的绝对逻辑路径，初始源码归档、冻结和失败日志保留；重新发布 launch_v2 冻结，
  从头启动。两次启动不混用实验产物。
- launch_v2 的首个 KG 阶段第 50 题出现文档抽取 initial 和既定一次 repair 均无法解析。
  此轮已有成功 checkpoints、失败日志及旧冻结完整隔离至 `archived_runs/launch_v2`，
  不能混入 launch_v3 正式结果。既有内存 usage 未落盘部分不能据此宣称完整成本或补零。
- 根据修订方案 §25 的 `malformed-output handling` 要求明确文档级耗尽处理：只对
  `StructuredOutputError` 返回带状态、错误、全部响应原文、SHA-256、request/model 引用、
  finish reason 与真实 usage 的失败提取记录；该文档贡献 0 条可用事实，其余文档继续合并。
  题目和分母保留，不伪造关系，不把失败写成成功空图，不将 KG 缺失自动计为最终 QA 0 分。
  网络和环境错误仍中止。此修复不改 8192 输出上限、一次修复、seed、提示、事实 schema、
  QueryAnalyzer、候选处理或硬策略；后续格式传输约束另行留证。
- 正式 KG 质量产物与总结报告追加文档失败率（全部尝试文档为分母）、受影响问题数/率、
  修复率及明确 `finish_reason=length` 的截断率。汇总报告流式读取正式计划引用的完整
  `extract_kg` 产物，保留来源路径与 hash；缺失旧字段不当作零失败。HTTP 返回的耐久日志
  与科学 KG 产物各自保留，避免解析失败导致成功 HTTP 请求的原文和成本证据随线程丢失。
- `smoke/core_bounded_2wiki_64` 的旧候选序列化验证共 192 个模型-问题组合，188 通过、
  4 个因候选实际内容超出 256 token 而失败；这不是 KG 格式空白循环，也不是新提示验证。
  旧源码已存 `source_before_candidate_serialization_fix.tar.gz`，原输出和 HTTP journal 保留。
  随后将提示版本更新为 `five_strategies_v3_compact_document_refs`：各检索文档统一使用
  rank 顺序的 `D1…Dn`，有图/无图/再生共享同一映射；解析后确定性还原真实引用 ID，
  未知引用原样保留。提示、修复和单行示例统一要求紧凑 JSON、reasoning 至多 20 个英文词，
  保留完整答案、所有不同引用与完整实体名；一次修复和 256 token 上限不变。原始输出、
  引用映射和修复输出一并留证。文档/实体/路径内容、五策略语义和硬资格判定均不修改；
  新源码需在独立后续 smoke 中验证，不能以旧 188/192 结果声称新版本验证通过。
- 紧凑序列化的独立 64 题验证仍遇到 Llama 的 `350ec8b80bde11eba7f7acde48001122`：
  最终 repair 在 256 token 处截断，完整 answer 已闭合，但冗长 reasoning 未闭合，
  两个可选列表尚未输出。此后只增加严格 EOF 恢复，不再调整提示或预算：实际一次修复
  用尽、final `finish_reason=length`、整个输出为候选 schema 合法 JSON 前缀时，保留完整
  answer、完整字段/列表项和 reasoning 已输出且可精确解码的前缀。未完成实体/引用不补全，
  未完 escape 不推断；未知/重复 key、真实语法错误、类型错误和无完整答案仍拒绝。
  `partial_serialization`、已恢复/未完整/未出现字段及全部 raw attempts 留证。软评分公式
  和硬资格不变，但可选字段缺失会影响原软评分，因此不称整候选无损，也不计作图过滤。
- 对已保存 2072 条响应的离线重放确认：2066 条完整响应核心字段不变，4 条初次长度失败
  被实际修复解决，唯一最终尾截断响应可按新规则保留完整答案及 1082 字符 reasoning 前缀。
  原题的独立真实完整流程随后通过，共 12 次调用（含一次修复、一次再生）；这次 repair
  输出完整 JSON，未实际触发 partial。两项证据分别证明历史输出恢复和真实流程可运行，
  不能混称一次新模型调用触发并验证了 partial。
- 总报告中的候选恢复数按正式 `run_baselines` 产物逐方法、模型和集合统计，覆盖已保存
  初始/再生候选；仅 Gate `generate_candidates/select_candidates` 中的独立产物不在该分母内。
  原始阶段缓存可被多个方法复用，各行不能相加解释成全 campaign 独立调用发生率。
- launch_v3 在第 65 题 `4b72962a086e11ebbd62ac1f6bf848b6` 的 QueryAnalyzer 终止：
  initial 和一次 repair 都在 `comparison:` 后持续输出空白至 512 token。已有 64 份图及
  64 份 usage 随 artifacts 完整隔离至 `archived_runs/launch_v3/artifacts`，HTTP journal 原地
  保留，不混入 launch_v4。前 32 份检查点来源/计数/usage 审查通过仅属于失败运行中的
  检查点审查，不表示该阶段完成或 KG 事实准确率通过。
- query analysis 使用由同一 question-specific schema 编译的 bounded-whitespace grammar；
  prompt、512 上限、seed、温度及一次 repair 不变。原失败题的独立实测只调用一次，
  245 input/38 output token、finish=stop、0 repair；该证据只证明此问题的格式可运行性，
  不证明问题分析语义准确率，也未实测触发耗尽失败分支。
- QueryAnalyzer 仅在 initial 与实际 repair 都耗尽 `StructuredOutputError` 时返回显式
  `analysis_failed`、空 seed、comparison=None，保留两次 raw/usage/request/finish/error；
  不猜实体，不将 HTTP/环境错误转换成空分析。文档抽取和题目继续保留。空 seed 沿既有
  entity_path 不可行（conclusive仍True）或 comparison 不可解析，再进入既定再生/soft
  fallback；不修改路由/硬谓词。报告独立给出问题分析失败率与修复率，不与文档失败合并；
  缺失旧字段记None，不填0。格式失败造成的候选淘汰不作为图语义有效性的独立验证。

DeepSeek 调用依据：[Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
和 [JSON Output](https://api-docs.deepseek.com/guides/json_mode/)，固定非思考模式与 JSON 输出。

## launch_v3：结构空白与失败留证

launch_v2 的首个正式 KG 批在第 50 题发生文档输出格式失败。49 题已完成的
检查点及全部数据准备产物整体保留在 `archived_runs/launch_v2`，目录迁移映射
单独保存。该失败运行不进入最终论文结果；旧实现未完整落盘的在途请求成本不补零。

对原失败文档的独立复现发现，初次抽取和一次修复都在 JSON 字段之间生成了连续
约 6.2 万个空白字符，耗尽 8192 token。现将同一文档 schema 离线编译为 EBNF，
仅将结构元素之间的连续空白限制为最多 8 个字符。资产包含 schema、语法与编译
参数和 SHA，正式运行只校验加载，不启动编译器。模型、提示、事实字段、最多
40 条 triple、8192 token 及一次修复保持；没有更改模型服务配置。两个已知失败
文档已在相同条件下一次成功，分别输出 440 和 1189 token。此格式限制仅用于
文档 KG JSON，不是基于图谱事实约束最终答案的解码机制。

launch_v3 启用逐物理请求即时持久化记录。请求和响应在领域解析前落盘，保存原文、
完成原因和实际返回的用量；未返回的用量保持未知，不写为零，不记录凭据。

## launch_v5：实体表示边界与已证明等价的产物导入

launch_v4 完成了 2Wiki tune 500 和 Hotpot Gate 300 的图谱抽取，在 Hotpot tune
第 175 题构图时遇到实体 `.`。源文档确有专辑名 `.`，模型并非凭空制造该名称；
既有实体归一化移除标点后无法表示它。只把实体名、triple head 和 entity tail 的
这一构图前置条件提前到 parser，进入既有一次 repair／文档失败留证路径。
不修改原始数据、归一化、图构建、schema、提示、模型、预算、路由或评分。

对已提交产物的 4868 次文档返回进行了独立旧／新 parser 重放，成功数据与失败
错误消息逐次完全一致，974 份阶段图结果也与原始值一致。974 是按集合区分的
记录数，包含 Gate 与 tune 的重叠题，不是独立问题数。失败第 175 题及其未提交
在途响应不属于导入范围。原始 journal 保留，不将这些旧失败调用冒充新输出。

因此 launch_v5 通过[显式导入协议](COMPATIBLE_ARTIFACT_IMPORT.md)保留原位产物。
新冻结绑定旧冻结、源码归档、逐次解析证明和完整文件闭包的 SHA；首次续跑核对
精确闭包，每阶段继续校验导入字节不变。正式报告披露来源，不称旧记录重新生成。
不具备上述证明的跨冻结混用仍被拒绝。可归一化表示性与事实真实性是不同问题，
文档失败率包含这种表示限制，不能直接解释为 KG 事实错误率。

## launch_v5 候选字段循环与后续格式协议

launch_v5 完成三个数据集各 500 题 tune 图谱及 Hotpot Gate 300 题图谱；之后完成
2Wiki 的两个小模型候选和 Hotpot Gate 的 Llama／32B 候选，在 Qwen7 Gate
第 144 题 `5ac4e13f554299076e296e2d` 的 entity_anchored 策略停止。initial 和
既定一次 repair 均用尽 256 output token：完整 answer 后出现未知顶层字段
`Lulu`，继而循环生成重复 `D1` 字段。严格 EOF 恢复正确拒绝该输出，不能把未知
字段污染当作仅缺闭合括号的安全前缀，也不能额外抽样直到成功。原始问题本身
包含未闭合引号片段，仍按下载数据保留，不修订题目或补写内容。

后续协议对候选提示中既有的 answer、reasoning、cited_document_ids、
supporting_entities 四字段增加纯 JSON 格式 schema 和 bounded-whitespace
grammar。answer 先输出，字段类型固定，字符串及列表元素保持自由；不使用
gold、不枚举图实体、文档 ID 或允许答案。三个 backbone 的有图、无图、去路径
及受限再生候选共用该格式协议，提示、温度、seed、256 token、一次 repair、
既有 EOF 恢复、评分、硬谓词及再生预算保持。此约束仅规范 JSON 格式，不能
称为依据知识图谱事实限制答案的 token-level constrained decoding，也不保证
答案自身截断等所有格式错误都可恢复。

字段 grammar 会改变生成分布。因此旧候选全部保留归档并从新正式结果排除，
不能以解析等价声称旧候选来自新协议。3502 个候选相关文件已逐 SHA 校验移至
`archived_runs/launch_v5/artifacts/candidates`；完整原产物备份、旧冻结、源码归档、
HTTP journal 和迁移映射均保留。未产出候选派生的调权、选择或 QA 结果。
data、retrieval、KG 和准备阶段计划仅可通过独立上游输入闭包证明保留，且保留
v4→v5 的原始归一化修复来源链。新冻结发布和真实验证完成后才能恢复正式执行。

同一原题的有限基线诊断随后确认格式问题也会中止既有比较方法：Qwen Naive
和 Llama SC 的输出含未知字段污染，Llama CoT 为完整答案／推理后的合法 JSON
前缀尾截断，Qwen ToT 的一个中间 completion 为含未知字段且缺 answer 的完整
JSON。诊断实际发出 16 次 HTTP 请求、取得 20 个 completions；方法内失败后的
未发 SC 样本及 ToT 分支未补发，不能按成功运行预算填入费用。原始请求和响应
保存在 `smoke/baseline_contract_5ac4e13f_launch_v5`，不进入正式比较。

据此同时规范各基线原有的 answer/reasoning、answer/thought、ranked_candidate_ids
输出契约，各用独立格式 grammar；不套用四字段候选契约，不增加 repair 或采样。
两字段 grammar 允许两种字段顺序，保留 CoT／SC 的 reasoning-first 和 ToT 的
thought-first 能力，不强制先输出答案，也不改原提示的推理顺序。
EOF 恢复仅处理 actual finish=length、已闭合 answer、无未知／重复字段的合法
契约前缀，保留真实可解码推理／thought；排名不恢复或猜补，中间和最终 answer
分别保持原有合法性要求。SC 投票和 ToT 搜索、分支及物理请求预算保持，失败和
恢复均留证。基线专用批量传输支持 grammar，共享 KG 模型调用适配器保持原样。

候选格式修复在原失败题的三模型真实验证均通过：每模型 5 个 graph、5 个
no-graph 和既定 1 次 regeneration，共 33 个请求，0 repair、0 length。Qwen7
原失败 entity_anchored 请求的模型、提示、温度、seed 和 256 输出预算逐字节
相同，仅输出格式字段改变。验证无 KG 调用、无 gold 字段、无 QA 评估或调权，
不作为论文效果结果；完整证据在
`smoke/candidate_grammar_validation_5ac4e13f_combined.json`。

基线格式修复的同题一次实测发出 21 次请求、27 个 completions，全部 stop；
两个模型的 Base／Naive／CoT／SC 八个方法流程均通过。Qwen ToT 虽走完既定
5 次请求和 11 个 completions，最终投票却遗漏 6 个当前候选 ID 中的 1 个，
仍被原有完整排列校验拒绝。此为投票契约错误，不能当作 EOF 修复，也未补猜
排名。后续把原有“全部当前 ID 不重不漏”要求编码为动态完整排列 grammar：
所有排列均允许，只使用当前搜索节点 ID；不规定排名优劣，不使用 gold 或
图事实，不改变搜索、生成预算、提示或调用次数。原后验完整排列校验保留，
每个实际投票请求保存允许 ID 集合及 grammar／schema SHA。

独立 matcher 验证发现 xgrammar 0.2.3 的通用 any_order 选项可接受重复已知键，
因此两字段格式采用两种固定合法顺序的 grammar 并集，而非依赖该选项；字段
仍可任意先后且各出现一次。ToT 投票 grammar 穷举验证全部 3! 与 6! 排列均
可接受，并拒绝少、多、重复及未知 ID。原题 Qwen ToT 随后单次真实流程通过：
5 次请求、11 个 completions，全部 stop、0 repair、0 partial，输入 6848／输出
656 token。解码参数保持；最后一次投票含这次新生成的分支文本，不声称跨两次
运行所有提示字节均相同。证据位于
`smoke/baseline_contract_5ac4e13f_launch_v5/bounded_vote_validation`。

新代码的完整测试为 595 passed、5 skipped；其中 3 项语法 matcher 测试另在
指定解释器的独立进程执行通过，余下 2 项属于先前已验证的 GraphRAG／LightRAG
隔离环境桥接检查。compileall 通过。上述均为实现验证，不是论文 QA 效果数据。

## launch_v7：调参分组键修复与完整生成产物保留

launch_v6 完成了 B 阶段全部 13 组首轮候选和 10 组受限重生成处理，在全局调参
的第一组聚合处停止。分组键 `dataset|model|question_id` 用于隔离数据集和模型，
候选仍保存原始 question_id；旧调参代码却用分组键构造 CandidateScore，因而
被聚合器原有的跨题校验正确拒绝。首组即失败，未发布任何正式权重或权重试验表。

生产修复仅为两处精确替换：CandidateScore 的题目 ID 取候选原始 question_id，
内部循环按字典 values 的原顺序处理各组。分组本身、候选、特征、聚合器校验、
评分公式、8008 组 simplex 网格及所有生成依赖均不改变。18 项相关回归通过；
同一真实首组在旧源码下重现错误，修后完成全部权重向量的离线诊断，无模型调用，
未把单题诊断权重或指标当作正式结果。

这次变更不影响生成分布。22384 个现有产物文件已完整备份并逐字节核验，保持
原位、原来源和原成本；不删除、不重新生成、不用新版本名改写旧记录。新导入
协议 `gcro-unchanged-generation-before-tuning-import-v1` 绑定 v6 冻结、源码归档、
真实失败 state、调参和整个 B 阶段的非零执行回执、完整产物备份与 23 批生成闭包，
并原样验证 v5→v6、v4→v5 的历史证明。旧两套协议不扩大范围。只接受上述两处
精确科学代码变更，所有其他生成依赖必须保持原字节；已存在的评分或后续结果
不得混入。首次接续验证精确文件清单，以后持续验证导入字节不变。

完整生成盘点覆盖 25500 个首轮候选和 4200 个受限再生处理题次；这些是按模型和
条件区分的题次，不是独立问题数。实际 28192 次请求均与 raw、usage 和 checkpoint
对应；42 次格式修复和 10 个最终 partial 保留。受限再生触发 2650 次，2627 次
之后仍无硬可行候选而使用既定 soft fallback；未触发的 1550 题次无模型调用。
这些运行记录不证明 QA 收益或 KG 事实精度，不能据此放宽硬约束或改动实验网格。

原 v6 请求日志继续位于 `evidence/model_requests/launch_v6`；v7 新请求使用独立
日志目录，导入的 usage 只按原口径计费一次。此前计划在 B 成功边界接续后台的
操作因上述真实失败而取消，原 supervisor 已正常收集失败并退出。新冻结核验
通过后，以独立进程会话及数据盘常规日志文件启动同一实验流程，先复用完整生成
结果，再重新执行 CPU 调参和后续阶段；不再依赖当前工具的 stdout 管道。

## launch_v8：QA 验收协议名称同步，保留已完成的正式结果

v7 全局调参已完成 3000 个 dataset×model×question 分组、8008 个权重向量。
随后 Gate1 得到 pivot：H+ 的 120 题中，初轮过滤后 36 题保留至少一个正确候选，
题级 oracle retention 为 0.30；该指标不是最终 QA 正确率。此 Gate 不是
inconclusive，不触发其自身扩展；其他 Gate 的 1000 题规则维持用户已确认方案。

Gate2 已生成 1500 个方法／种子×题目结果，QA 子命令成功，但 C 后验验收仍要求
旧 `squad_hotpot` 协议名，producer 已使用
`squad_hotpot_explicit_native_abstention_zero_v1`，因而被缓存配置校验拒绝。
修复严格限定为 `scripts/run_campaign.py` 两处验收字面量同步，不修改 producer、
评分计算、已发布评分、模型输出、调参权重或任何阈值。

通过独立 validator-name-only import 证明保留 v7 全部既有产物，并完整核验此前
历史来源链；不修改旧三个证明模块。旧产物连同断点、manifest、用量保持原位并
另存完整备份。新运行仍以独立后台进程及数据盘日志启动，首次核对 failed head
与完整清单，同一新冻结后续允许新增输出但不改导入字节。请求 journal 和费用
保留各自原来源；报告明确本次已导入正式权重、Gate1 和 Gate2 的完整评分，不能
沿用上一轮“只导入生成，重新调参”的历史描述。

## launch_v9：补齐多样性候选 sidecar 来源检查

v8 成功复用此前结果，并发布 Gate2 配对统计与多样性；模型请求 journal 为零。
后验验收漏列 producer 已保存的 `candidates_manifest:0`，导致 c35 之后整阶段 C
退出。修复仅在原 Gate2 初始／扩展共用验收分支补入候选 sidecar 的精确 SHA，
保留整个来源映射严格相等校验。producer、统计公式、数据、模型、权重、候选和
Gate 阈值均不改变，已发布的统计及多样性完整保留，不重新计算。

全量 v8 库存另存原字节备份，并通过新独立 proof 绑定源码精确插入、旧失败
head、C 计划、两个成功子步骤与整阶段失败回执。原四个历史 proof 模块不变。
新的 freeze 校验通过后，由同样的独立后台 Supervisor 策略继续，原成本只计一次。

C40 原命令另行重定向至 reports 诊断目录，producer 和完整 Gate 验收均通过；
主比较 GCRO−无图多提示 ΔEM=−0.02，95%区间[−0.05,0.01]，按冻结规则为
inconclusive，须使用既定 gate_expanded-1000。诊断不是正式 C40 完成，正式
判定及扩展由接续流程发布，继续使用未触碰 test-1000 的已公开开发集题号。

## launch_v10：原生数字短答案解析兼容

v9 的正式 Gate2 为 inconclusive，Qwen32 的三方法 300 题和配对统计已完成。
Qwen7 完成前 129 题后，在 qid `5ae1d32a554299492dc91b9c` 的 LightRAG 原生
最终响应 `{"answer":2011}` 上中断。错误文字“no non-empty short answer”同时覆盖
了非字符串和空字符串；原始缓存确认这是数值类型问题，不能称为空答或弃答。

仅修改部署 runtime 的一处 JSON 读取表达式，以 parse_int/parse_float 保留数字
原词法文本；2011、2011.0、1e3 不相互转写，不增加调用或改变生成/评分。既有
429 个正式原生答案回放等价，全部 57 项完整任务和 387 个 Qwen7 局部断点保留。
来源证明、全量备份和新冻结按独立协议保存，原五层证明及历史产物不改写。

Qwen7 的 140 个原生工作区中，129 个有方法断点，另有 10 个完成标记与 1 个
解析失败工作区；后 11 个缺少持久化的完整响应及实测用量。原缓存全部保留，
未提交单元按原断点机制重新执行，旧额外成本披露为未知，绝不补零或择优取答。
最终报告需区分保存的正式方法成本与累计执行开销，后者不能宣称完全精确。

用户已确认的 DeepSeek-v4-pro 辅助标注、KG 人工精度限制及 Gate dev1000 扩展
继续有效；Gate1 pivot 和当前 Gate2 inconclusive 不构成调整阈值/选题的理由。

## 2026-09-06：v10 完成 Gate 扩展后修复 full-D BM25 调度参数

v10 在 2026-09-05T16:16:34 UTC 完成 Gate2 的独立 1000 题整轮扩展。
GCRO EM=0.337，无图 EM=0.351；主比较 ΔEM=-0.014，95% CI=[-0.031,0.003]，
Holm p=0.11558844115588442，状态仍为 inconclusive；唯一扩样已用尽，不再扩样。
次比较 GCRO−SC 三 seed 题内均值为 -0.044，区间 [-0.0666667,-0.0223333]，
Holm p=0.00039996000399960006，负向结果保留且不替换主比较。通用 rationale
误称区间覆盖 meaningful improvement；上界 0.003 实际未达正向门槛 0.005。
这是文字勘误，分类器数值分支与状态正确，原正式结果不改写。

随后 full-D 首个 BM25 命令因错误的 `--workers 32` 被生产 CLI 拒绝；失败发生在
任何 D 检索或模型调用前。最小修复只令 `ensure_retrieval` 对 BM25 传 1、对 BGE
保留配置并发。累计 71 项完成任务的 57,447 文件已非破坏归档并逐 SHA/size 回读。
新建独立窄导入证明及 v11 freeze 后续跑，旧六层证明和全部科学产物保持原字节。
Qwen7 的 v10 Gate3 已是完整 300×3 结果；v9 的 387 断点只作为祖先历史边界保留。

扩展 B 的 no_graph 缓存与 C 的 fresh 五策略对照是两条物理生成流，逻辑 request ID
可能相同而 service response ID 不同。生产用量汇总不按逻辑 ID 静默去重；方法成本
与已知工程开销分别报告，GCRO 本地选择的零新增调用仍须合并绑定的上游成本。
旧 11 次未提交原生尝试的完整成本仍不可恢复。DeepSeek 辅助标注和人工证据局限
继续按用户最新决定执行；完整 test 实验与固定同 300 题的 Gate3 自提图诊断仍待运行。
