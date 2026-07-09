Agent调度与任务编排：基于Kahn算法实现DAG任务调度器，自动解析依赖、同层级asyncio并行执行；支持10级优先级、超时终止、指数退避重试、死信队列和依赖失败级联取消；提供三层作用域(Task/Session/Global)ExecutionContext和取消令牌。

三层记忆系统：模拟人脑记忆模型，构建工作记忆(20条，重要性/相关性/时效性加权淘汰)→短期记忆(TTL 30min)→长期记忆(JSON+SQLite持久化)架构；基于sentence-transformers在写入时预计算embedding，查询时余弦相似度语义排序+关键词混合检索；记忆生命周期涵盖衰减→embedding相似度合并→低权重归档。

多轮对话策略：8状态FSM驱动对话流转，3层级联意图分类(规则→embedding余弦匹配→DeepSeek兜底)；滑动窗口+Token预算控制的上下文管理器，超限自动压缩旧轮次并支持LLM重写摘要；FlowController定义(状态,意图)→Action决策逻辑，最终通过LLM将Task结果JSON转为自然语言回复。
