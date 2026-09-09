# 显式审核导入旧冻结产物

正式 campaign 默认只允许同一输入冻结内续跑。源码发生改变后，不能仅因科学配置哈希相同，就继续使用既有模型产物。

最初两种独立、严格限定的导入协议是：v4→v5 的 KG parser 修复导入，以及 v5→v6 的上游源码不变导入。后者仅导入数据、检索、KG 和准备计划；新的候选和基线输出格式在新冻结下重新执行。两种协议均不把旧记录改写成新版本生成，也不允许缺少证明的普通跨版本 resume。

## 冻结与启动

先完成代码修改、来源变更 allowlist、旧源码归档校验、逐 attempt 解析等价审计，以及既有产物文件闭包审计，再调用 `scripts/snapshot_campaign_inputs.py --compatible-artifact-import /absolute/path/proof.json`。证明绑定目标代码 inventory SHA；新快照挂载证明的绝对路径、文件 SHA 与 manifest SHA，避免证明与快照互相引用文件 SHA 形成循环。

新快照仍执行完整的源码、配置、数据、模型、第三方实现和环境校验。科学输入必须与来源冻结相同；只有模型请求 journal 保存路径可在证明的运行属性检查中变化。模型 endpoint、timeout、retry 参数没有豁免。

Supervisor 使用新快照与 `--resume` 启动时，只接受来源为此前 **failed** 状态 head 的证明，并精确匹配来源 snapshot 和 sidecar SHA。worker 数、模型辅助标注设置等其他启动策略仍须相同。首次跨冻结启动必须核对 `artifacts/`、`runs/`、`results/`、`audits/` 下的全部既有文件与证明清单完全一致；漏列、额外文件和改变哈希都会停止启动。已有这些目录的文件但没有旧 supervisor head 时，同样必须显式 `--resume` 并通过完整清单证明。

旧文件保留原位，不改写 payload、manifest、题级记录或用量。后续新增文件属于当前冻结的执行流程；同一新冻结的再次 resume 允许新增文件。每阶段验证仍会逐一核对所有导入文件的固定哈希，不允许改动导入文件。此运行边界由完整 Supervisor 正式入口及其互斥锁管理，不能用直接调用子编排器代替来源验证。

## 证明范围

证明必须固定旧 snapshot、snapshot manifest、源码归档、解析等价审计及其 sidecar 的 SHA，列出精确源码变更 allowlist，列出每个导入文件的绝对路径、大小和 SHA。已提交 KG 与用量断点成对检查，缺失或失败题不能伪称已有成功产物。准备数据和检索产物同样属于来源文件闭包。

每个已导入抽取记录的所有实际 attempt 都要比较旧、新 parser。成功输出需在序列化层面精确相同；失败的异常类型和消息需相同，因为错误消息会进入既定 repair prompt。最终成功结果相同并不足以证明先前 attempt 的行为等价。审计仅重放已有原文，不发新模型请求、不读取 gold、不计算 QA。

## 报告披露

Supervisor state、新快照、阶段验证和最终报告保留证明来源。报告列出旧冻结路径与 SHA、导入证明路径与 SHA、逐次解析审计路径与 SHA，并明确旧记录没有重新生成。清单文件数包含产物、断点、manifest 和用量文件，不能当成问题数或新的模型调用数。

## v5→v6：只导入上游产物

`src/gcro/upstream_provenance.py` 定义独立的 `gcro-unchanged-upstream-candidate-format-import-v1` 协议。原 `src/gcro/provenance.py` 及旧证明不改写，新验证入口只在这两个明确协议之间派发。

准备导入前，旧候选连同全部断点和用量证据归档保存。新的证明只允许 `artifacts/data/`、`artifacts/retrieval/`、`artifacts/graphs/`、`artifacts/plans/` 中的文件；首次精确清单检查发现 `artifacts/candidates/`、`artifacts/scoring/` 或 `runs/`、`results/`、`audits/` 中的任何文件都会拒绝启动。准备计划也属于旧证明的闭包，必须保留原路径和 SHA。

新证明绑定 v5 freeze/sidecar、v5 源码归档和完整目标源码 inventory。归档中所有 `src/`、`scripts/`、`configs/`、`deployments/` 源文件均逐项对应旧冻结 SHA。只允许源码中明确列出的 Candidate 输出格式、基线专用输出格式、证明接线、测试及文档文件变化；所有未声明文件必须逐字节不变，禁止用目录通配符扩大修改范围。数据、检索、KG、共享模型 adapter、科学配置以及旧 parser 重放工具属于必须保持原字节的依赖。

v5 挂载的 v4→v5 证明被完整嵌套校验，其 freeze/archive、解析等价审计及全部原始产物 SHA 仍然生效；每个祖先导入文件还必须出现在新证明的文件闭包中。新产生于 v5 的 KG 依据未改变的上游依赖闭包导入，不伪称再次运行过模型或解析修复。不存在以 v6 证明覆盖、替换或忽略旧来源证明的路径。

旧解析审计还登记了 121 个源码输入，其中候选及基线文件现已改变。新协议只对旧审计明确列出的这些源码行使用 v5 冻结归档的历史只读视图：原行 SHA/大小、v5 冻结 inventory 和归档原字节三者必须一致。未列路径不能凭源码目录前缀进入视图，所有图、用量、请求 journal 和证明等非源码输入仍按原实文件检查。旧 validator 的函数代码在隔离 globals 中执行，不替换模块全局函数、不改旧证明；普通旧协议验证仍拒绝当前源码漂移。历史视图的文件清单、数量和归档 SHA 单独写入新证明及报告，不能据此声称当前全部代码没有改变。

所有源文件修改与测试结束后，先执行 `scripts/audit_upstream_artifact_import.py --source-snapshot ...launch_v5.json --source-archive ...launch_v5.tar.gz --campaign-root ... --output ...`，再用原 snapshot CLI 的 `--compatible-artifact-import` 挂载新证明。证明发布前会做完整校验，并拒绝覆盖已有证明。首次导入后的新候选和其他产物允许出现，但所有导入旧文件仍必须维持原字节。

报告明确：候选四字段 grammar 只约束 JSON 结构，不依据图事实限制 token 或答案；graph/no_graph/再生以及三个 backbone 共用，旧候选归档重跑且不进入新结果。基线采用各自既有输出字段契约，不能把候选四字段套到所有方法；raw、repair、partial 的统计口径保持原定义。


## v6→v7：在调参失败边界保留已完成生成

第三种协议为 `gcro-unchanged-generation-before-tuning-import-v1`，实现于 `src/gcro/generation_provenance.py`，统一入口为 `src/gcro/artifact_imports.py`。原 `provenance.py`、`upstream_provenance.py` 保持原字节；v5→v6 协议继续排除候选，不能用本次协议反向扩大其范围。

本次只允许 `src/gcro/scoring/tune.py` 相对 v6 归档做两处精确字符串替换：`CandidateScore` 第一参数由池分组名 `question_id` 改为 `row.candidate.question_id`；循环由 `for question_id, rows in by_question.items():` 改为 `for rows in by_question.values():`，保持插入顺序并去掉未使用的局部名。目标完整文件大小及 SHA 必须等于两次替换产生的字节，不能借文件 allowlist 改动其他逻辑。测试及证明接线、文档仅允许新模块列明的精确路径；所有其他代码、科学配置、模型、生成、KG、restricted 流程、features 和 aggregate 保持原字节。

证明绑定 v6 freeze/sidecar、源码归档、不可变的 failed attempt/state、该次 B 计划/sidecar，以及 `b90_tune_global_scorer` 和 enclosing standard_B 两条真实非零退出 receipt 与日志。不能使用 state 顶层旧的 `return_code=0` 判断失败；该值可能来自先前成功阶段。全局 receipt ledger 允许随后追加，但证明所列两条原记录必须仍唯一存在且内容不变。失败 state 固定为 `evidence/supervisor/attempts/<attempt>/state.json`，不绑定会随新启动更新的 head。

首次导入完整闭包为 22,384 文件：原上游 3,692，加候选 18,692。候选包含 13 组首轮、10 组 restricted 再生、46 个 canonical 产物及 sidecar、18,600 个题级候选/usage items。证明独立验证 manifest 配置、输入哈希、ID 顺序、产物条数，并逐题检查外壳及内层候选的原 question_id、model、index、round、strategy；restricted 必须保留唯一 empty-set 再生轮次和相应 decision/selection 身份。canonical 和 usage 必须等于原 checkpoint 展平，候选的原 request_id/slot/round/finish 与正调用 usage 一一对应，component marker 不得伪造模型调用。不重算 graph 约束、候选或 gold。

导入文件必须恰好为已验证祖先闭包与 23 个已完成任务声明的 canonical/sidecar/items 集合。孤立候选、遗漏文件、scoring、runs、results、audits 产物均不能进入首次导入。完整 preserved_artifacts.tar.gz 的每个 regular 成员须与清单原路径/大小/SHA 一致；拒绝路径越界、重复成员和链接。恢复备份只能恢复原字节，不改写 manifest 或成本。

v6 挂载的 v5→v6 证明以原 v6 snapshot 调用原 validator，继续嵌套验证 v4→v5 及既有历史源码视图，不新增历史路径替代规则。新快照绑定目标 inventory 与证明 SHA。Supervisor 仍要求 `--resume`、failed 来源、相同运行策略和来源 snapshot 身份；跨冻结时还必须精确匹配该次 failed head 的文件 SHA。即使从保全材料恢复且没有当前 head，来源失败策略也不能改变。

发布入口（只在全部源码、测试及文档收口后执行）：

```bash
python scripts/audit_generation_artifact_import.py \
  --source-snapshot /absolute/path/formal_campaign_inputs.launch_v6.json \
  --source-archive /absolute/path/formal_sources_launch_v6.tar.gz \
  --source-failed-state /absolute/campaign/evidence/supervisor/attempts/FAILED_ATTEMPT/state.json \
  --preserved-artifact-backup /absolute/campaign/archived_runs/launch_v6/preserved_artifacts.tar.gz \
  --campaign-root /absolute/campaign \
  --output /absolute/campaign/evidence/compatible_import/launch_v6_to_v7/import_proof.json
```

随后以原 snapshot CLI 的 `--compatible-artifact-import` 挂载，完整 verify 后再由 Supervisor `--resume` 启动。首次要求现存目录清单完全相等；后续可以产生新 scoring/Gate/下游产物，但所有导入文件仍逐 SHA 固定。新 CPU 调参可以读取旧候选，不能因此重跑生成或声称候选由 v7 生成。

最终报告单独披露本次保留 v6 候选及原成本，仅重执行失败的 CPU 调参；更早 v5 候选归档重跑属于 v5→v6 历史。已导入的生成请求保留在 launch_v6 journal，新请求进入 launch_v7；只扫描后者不能宣称覆盖所有正式请求，不复制请求或重复累计用量。纯格式 grammar 的非图事实约束性质及 raw/repair/partial 统计口径不变。

## v7→v8：仅同步 QA 后验验收的协议名

`gcro-validation-protocol-name-only-import-v1` 是独立的第四种协议。v7 已完成全局调参、Gate1、Gate2 的 1500 个方法／随机种子×题目结果和 QA 评分；QA 子命令成功写出两份产物，随后 C 编排器因后验验收使用旧协议名而退出。此次唯一业务源码差异是 `scripts/run_campaign.py` 两处 `"metric_protocol": "squad_hotpot"` 替换为 `"metric_protocol": "squad_hotpot_explicit_native_abstention_zero_v1"`。目标完整文件必须恰等于对 v7 源归档做这两次替换；不能放宽配置、输入哈希或题号检查。评分 producer、指标计算、候选、调参、图、模型、约束及所有科学配置均不变。

新证明绑定 v7 freeze/sidecar、源码归档、不可变 failed attempt/state、C 计划、QA 子步骤成功回执与 C 整阶段失败回执及日志。原 failed state 中顶层 `return_code` 可能沿用前一成功阶段，保留原值，按实际回执判定失败。来源 v7 挂载的 generation import 仍以原 v7 snapshot 调用原 validator，继续验证之前的全部历史来源；不修改旧三个证明模块。

本次完整库存包含已经发布的 scoring、method_runs、Gate1、Gate2 baseline/checkpoints 和 QA，不能沿用 v6→v7 的“不得存在下游结果”前提。对所有既有产物逐路径、大小及 SHA 核验，完整备份逐成员核对；已完成任务按修复后的严格验收器检查。checkpoint 与 canonical 的比较遵循各生产脚本原有的确定性物化过程，包括 baseline usage 最终补入的生成来源字段，不能宣称两者未经物化就是同一字节。任何未列文件、源依赖变化或导入字节变化均拒绝首次接续。

发布入口为 `scripts/audit_validation_artifact_import.py`，参数与 generation import CLI 相同，来源改为 v7，输出进入 `evidence/compatible_import/launch_v7_to_v8/`。完成证明、目标 freeze、全量 verify 后，由 Supervisor 以原运行策略和 `--resume` 接续。首次精确匹配 failed head SHA 与全目录库存；同一新冻结后续可新增产物，所有已导入字节仍须保持不变。不得重写原 manifest，不重新生成候选或重新调参，不为验收名称修复而重写 QA。

报告明确保留已完成权重与评分，不能沿用 v6→v7 的“未导入权重或 Gate”文案。请求来源分别保留 launch_v6 候选、launch_v7 Gate2 请求和 launch_v8 接续请求，成本按原 usage 只计算一次。Gate1 已有 pivot 结论维持原值，不因技术修复改变阈值或论文证据。

## v8→v9：补齐候选多样性来源 sidecar 的验收

v8 复用了 A19、B28 和 C 的前四项结果，成功发布 Gate2 配对统计及候选多样性，随后在 c35 后验检查退出。`evaluate_candidates.py` 的来源集合已包含 `candidates_manifest:0`，编排器却仅预期 candidates、selection_ids、config、matrix_config。第五种协议 `gcro-diversity-source-sidecar-validation-only-import-v1` 仅允许在 `run_campaign.py` 的 Gate2 初始／扩展共用分支加入该原候选 sidecar 的 SHA；完整目标文件必须精确等于源码归档施加声明插入后的字节。不能删除 producer 的哈希键、放宽整个映射比较或改写正式 manifest。

新证明由 `diversity_validation_provenance.py` 与 `audit_diversity_validation_import.py` 实现，原四个历史证明模块保持原字节，祖先按来源 v8 snapshot 调用原 `validate_validation_import`。完整导入包含原 51 个任务和新增 c30/c35 两项、全部库存及备份，绑定 v8 不可变 failed attempt、C 计划、两个子步骤成功回执和整阶段失败回执。统计、候选多样性、权重、QA 与模型产物原样保留；v8 没有新增模型请求。

## v9 → v10：原生数字答案词法兼容

v9 在 Gate3 Qwen7 第 130 题遇到完整原生响应 `{"answer":2011}`；旧 parser 将非字符串值和空字符串归入同一错误。第六种协议 `gcro-native-numeric-short-answer-lexeme-import-v1` 只允许部署 runtime 中 `json.loads(text)` 精确替换为 `json.loads(text, parse_int=str, parse_float=str)`。合法 JSON 数字按原始词法文本评分，不解释日期、不四舍五入、不转换布尔值、不从解释中推断答案；空值及非法格式继续报错。提示、预算、原生算法、评分、权重和 Gate 判定不变。

新模块 `native_numeric_provenance.py` 和发布脚本 `audit_native_numeric_import.py` 独立绑定 v9 源码归档、failed attempt、计划和真实成功／失败回执。原五层历史证明不改写。此前 53 项完整任务加上新完成 Gate2 决策及 Qwen32 基线、QA、统计共 57 项；Qwen7 的 129 题 × 3 方法共 387 断点另列为局部完成。429 个已发布原生答案必须通过新旧 parser 等价回放，全部产物／断点／manifest 保留原字节。

完整保存 300 个 Qwen32 和 140 个 Qwen7 的原生工作区及其缓存。Qwen7 未提交的 11 次尝试（10 个原生计算完成、1 个解析失败）没有完整响应和持久化计费 envelope，不能据完成标记伪造断点或补齐费用。恢复按原断点规则新建尝试，旧原件不删、不择优；原额外成本明确为未知。导入 inventory 包含工作区证据不等于声称每个工作区是可复用的正式方法结果。

证明、v9 freeze、完整 verify 后仍由相同策略的 Supervisor `--resume` 接续，首次精确匹配失败 head 和现存清单，以后持续核对导入字节。报告明确本次已导入 Gate2 统计与多样性，新增请求位于 launch_v9；不能将 v8 本地计算记作模型调用。C40 的独立诊断仅在 reports 路径验证下一交接，不能冒充正式 Gate2 已完成。

## v10 → v11：完整调度器的 BM25 worker 参数修复

v10 已完成标准 A19/B28/C14 与 Gate2 扩展 A1/B4/C5，共 71 项任务。
随后 full_D 首项 `d10_retrieval_bm25_hotpotqa_test` 将 `--workers 32` 传给
只接受 BM25 单 worker 的 CLI，在 `build_one_cache` 前退出，没有 D 产物或模型调用。
失败 head、具体 task 与 whole-D 的真实 rc=1 回执及日志均保留；head 中遗留的前一阶段
`return_code=0` 不能解释为 D 成功。

第七种协议 `gcro-full-bm25-worker-dispatch-only-import-v1` 只允许
`run_full_campaign.py` 的 `ensure_retrieval` 中一处完整归档字节替换：
`str(self.workers)` → `str(self.workers if context.retriever == "bge_rerank" else 1)`。
BM25 检索算法不变；BGE 与其他模型任务仍用既定并发，生成、预算、权重、QA、统计和
Gate 规则均不变。其余源码改动限于独立证明、调度导入接线、报告披露、测试和本节文档。
直接经过真实检索 CLI 的测试覆盖 workers 1/9/32、续跑开关及全部检索命令。

`full_bm25_worker_provenance.py` 与 `audit_full_bm25_worker_import.py` 绑定源 v10
freeze/源码归档、失败状态、完成计划、成功及失败回执和精确产物闭包。原六层证明保持
原字节及原验证语义；源 v10 挂载的数值解析证明仍按其历史清单验证。
71 项完整产物共 57,447 文件已逐 SHA/大小封存，包含原 35,637 个未变文件与新增
21,810 个文件。Qwen7 此时已完成 300×3 正式结果，不能继续把祖先 387 个断点的历史
边界当成现批次未完成。旧 11 个未提交原生尝试的未知成本仍须保留披露。

只有正式发布新证明、v11 freeze、源码归档且完整验证通过后才能续跑；首次核验
同一失败 head、运行策略及精确现存清单。不得覆写结果、重跑已完成任务或放宽普通
跨冻结续跑规则。后续生成的产物进入 v11，旧结果继续保留原来源和用量。
